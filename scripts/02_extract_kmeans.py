"""Extract HuBERT 6th-layer features, fit K-means (K=500), and save frame-level pseudo-labels."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from transformers import HubertModel

from audio_utils import load_audio_16k, normalize_waveform


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sample_balanced_by_speaker(items: list[dict], max_utts: int, seed: int) -> list[dict]:
    if max_utts <= 0 or max_utts >= len(items):
        return items
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_spk[it["speaker"]].append(it)
    rng = random.Random(seed)
    for spk in by_spk:
        rng.shuffle(by_spk[spk])

    selected: list[dict] = []
    speakers = sorted(by_spk.keys())
    idx = 0
    while len(selected) < max_utts:
        added = False
        for spk in speakers:
            if idx < len(by_spk[spk]):
                selected.append(by_spk[spk][idx])
                added = True
                if len(selected) >= max_utts:
                    break
        if not added:
            break
        idx += 1
    return selected


def compute_output_lengths(input_lengths: torch.Tensor, model: HubertModel) -> torch.Tensor:
    return model._get_feat_extract_output_lengths(input_lengths)


@torch.no_grad()
def extract_batch_features(
    model: HubertModel,
    wavs: list[np.ndarray],
    layer: int,
    device: torch.device,
) -> list[np.ndarray]:
    lengths = [len(w) for w in wavs]
    max_len = max(lengths)
    batch = torch.zeros((len(wavs), max_len), dtype=torch.float32)
    attn_mask = torch.zeros((len(wavs), max_len), dtype=torch.long)
    for i, w in enumerate(wavs):
        batch[i, : len(w)] = torch.from_numpy(w)
        attn_mask[i, : len(w)] = 1

    batch = batch.to(device)
    attn_mask = attn_mask.to(device)
    outputs = model(batch, attention_mask=attn_mask, output_hidden_states=True)
    hidden = outputs.hidden_states[layer].cpu().numpy()

    out_lens = compute_output_lengths(torch.tensor(lengths), model).tolist()
    return [hidden[i, : int(out_lens[i])] for i in range(len(wavs))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dehubert_config.yaml"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-train-utts", type=int, default=0)
    parser.add_argument("--max-val-utts", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    cfg = load_config(args.config)
    root = args.config.resolve().parent.parent
    cache_dir = root / cfg["paths"]["data_cache"]
    codes_dir = cache_dir / "codes"
    codes_dir.mkdir(parents=True, exist_ok=True)

    train_items = json.loads((cache_dir / "manifest_train.json").read_text(encoding="utf-8"))
    val_items = json.loads((cache_dir / "manifest_val.json").read_text(encoding="utf-8"))

    train_items = sample_balanced_by_speaker(train_items, args.max_train_utts, cfg["training"]["seed"])
    val_items = sample_balanced_by_speaker(val_items, args.max_val_utts, cfg["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = root / cfg["paths"]["base_model"]
    model = HubertModel.from_pretrained(str(model_path)).to(device)
    model.eval()

    layer = cfg["kmeans"]["layer"]
    n_clusters = cfg["kmeans"]["n_clusters"]
    kmeans_path = cache_dir / f"kmeans_{n_clusters}.joblib"
    sr = cfg["data"]["sample_rate"]
    max_samples = int(cfg["data"]["max_audio_sec"] * sr)

    if kmeans_path.exists():
        print(f"Loading existing K-means model: {kmeans_path}")
        kmeans = joblib.load(kmeans_path)
    else:
        rng = random.Random(cfg["kmeans"]["random_state"])
        sample_items = list(train_items)
        rng.shuffle(sample_items)
        sample_items = sample_items[: cfg["kmeans"]["max_fit_utterances"]]

        feats_list: list[np.ndarray] = []
        for idx in tqdm(range(0, len(sample_items), args.batch_size), desc="Extracting K-means fit features"):
            batch_items = sample_items[idx : idx + args.batch_size]
            wavs = [normalize_waveform(load_audio_16k(it["path"], sr)[:max_samples]) for it in batch_items]
            feats_list.extend(extract_batch_features(model, wavs, layer, device))

        all_feats = np.concatenate(feats_list, axis=0)
        print(f"Fitting MiniBatchKMeans (K={n_clusters}) on {all_feats.shape[0]} frames...")
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=10000,
            random_state=cfg["kmeans"]["random_state"],
            n_init=3,
        )
        kmeans.fit(all_feats)
        joblib.dump(kmeans, kmeans_path)
        print(f"Saved K-means model to {kmeans_path}")

    all_items = train_items + val_items
    pending = [it for it in all_items if not (codes_dir / f"{it['utt_id']}.npy").exists()]
    print(f"Extracting codes for {len(pending)}/{len(all_items)} utterances...")

    for idx in tqdm(range(0, len(pending), args.batch_size), desc="Saving frame codes"):
        batch_items = pending[idx : idx + args.batch_size]
        wavs = [normalize_waveform(load_audio_16k(it["path"], sr)[:max_samples]) for it in batch_items]
        feats_list = extract_batch_features(model, wavs, layer, device)
        for it, feats in zip(batch_items, feats_list):
            codes = kmeans.predict(feats).astype(np.int16)
            np.save(codes_dir / f"{it['utt_id']}.npy", codes)

    print("K-means code extraction complete.")


if __name__ == "__main__":
    main()
