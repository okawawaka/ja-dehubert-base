"""Evaluate downstream phoneme recognition (Frame Accuracy & PER) on clean, ID, and OOD noise."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import HubertModel

from audio_utils import load_audio_16k, mix_noise_at_snr, normalize_waveform


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_lab_file(lab_path: str, n_frames: int, frame_shift_sec: float = 0.02) -> list[str]:
    """Convert .lab alignment file into frame-level phoneme labels."""
    intervals: list[tuple[float, float, str]] = []
    with open(lab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                intervals.append((float(parts[0]), float(parts[1]), parts[2]))

    labels = ["sil"] * n_frames
    for i in range(n_frames):
        t = (i + 0.5) * frame_shift_sec
        for start, end, ph in intervals:
            if start <= t < end:
                labels[i] = ph
                break
    return labels


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def collapse_phonemes(seq: list[str]) -> list[str]:
    return [k for k, _ in groupby(seq) if k not in ("sil", "pau")]


@torch.no_grad()
def extract_features(model: HubertModel, wav: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
    return model(tensor).last_hidden_state.squeeze(0).cpu()


def train_linear_probe(
    features: list[torch.Tensor],
    labels: list[torch.Tensor],
    num_classes: int,
    epochs: int = 25,
    lr: float = 1e-2,
) -> nn.Linear:
    x = torch.cat(features, dim=0)
    y = torch.cat(labels, dim=0)
    probe = nn.Linear(x.shape[1], num_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)

    batch_size = 2048
    for _ in range(epochs):
        perm = torch.randperm(x.shape[0])
        for i in range(0, x.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            logits = probe(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return probe.eval()


def eval_probe(
    probe: nn.Linear,
    model: HubertModel,
    items: list[dict],
    noise_pool: list[dict] | None,
    snr_db: float | None,
    ph2id: dict[str, int],
    id2ph: dict[int, str],
    sr: int,
    max_samples: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[float, float]:
    correct = 0
    total = 0
    total_edits = 0
    total_ref_len = 0

    for it in items:
        clean = load_audio_16k(it["path"], sr)[:max_samples]
        if noise_pool is not None and snr_db is not None:
            n_meta = noise_pool[int(rng.integers(0, len(noise_pool)))]
            noise = load_audio_16k(n_meta["path"], sr)
            wav = normalize_waveform(mix_noise_at_snr(clean, noise, snr_db, rng))
        else:
            wav = normalize_waveform(clean)

        feats = extract_features(model, wav, device)
        ph_seq = parse_lab_file(it["lab_path"], feats.shape[0])
        ref_ids = [ph2id.get(p, 0) for p in ph_seq]

        with torch.no_grad():
            pred_ids = probe(feats).argmax(dim=-1).tolist()

        correct += sum(int(p == r) for p, r in zip(pred_ids, ref_ids))
        total += len(ref_ids)

        ref_collapsed = collapse_phonemes(ph_seq)
        hyp_collapsed = collapse_phonemes([id2ph[i] for i in pred_ids])
        total_edits += edit_distance(ref_collapsed, hyp_collapsed)
        total_ref_len += max(1, len(ref_collapsed))

    frame_acc = 100.0 * correct / max(1, total)
    per = 100.0 * total_edits / max(1, total_ref_len)
    return round(frame_acc, 2), round(per, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dehubert_config.yaml"))
    parser.add_argument("--num-train-utts", type=int, default=120)
    parser.add_argument("--num-eval-utts", type=int, default=60)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    cfg = load_config(args.config)
    root = args.config.resolve().parent.parent
    cache_dir = root / cfg["paths"]["data_cache"]
    results_dir = root / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    train_items = [
        it for it in json.loads((cache_dir / "manifest_train.json").read_text(encoding="utf-8")) if it.get("lab_path")
    ][: args.num_train_utts]
    val_items = [
        it for it in json.loads((cache_dir / "manifest_val.json").read_text(encoding="utf-8")) if it.get("lab_path")
    ][: args.num_eval_utts]
    noise_manifest = json.loads((cache_dir / "noise_manifest.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = HubertModel.from_pretrained(str(root / cfg["paths"]["base_model"])).to(device).eval()
    dehubert_model = HubertModel.from_pretrained(str(root / cfg["paths"]["output_dir"])).to(device).eval()

    sr = cfg["data"]["sample_rate"]
    max_samples = int(cfg["data"]["max_audio_sec"] * sr)
    rng = np.random.default_rng(cfg["training"]["seed"])

    # Build phoneme vocabulary
    vocab = {"sil"}
    for it in train_items + val_items:
        vocab.update(parse_lab_file(it["lab_path"], 1))
        with open(it["lab_path"], "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    vocab.add(parts[2])
    ph_list = sorted(vocab)
    ph2id = {p: i for i, p in enumerate(ph_list)}
    id2ph = {i: p for p, i in ph2id.items()}

    # Extract multi-condition training features (clean + noisy SNR 0-20 dB) for linear probe
    base_feats, de_feats, train_targets = [], [], []
    for it in tqdm(train_items, desc="Extracting probe train features"):
        clean = load_audio_16k(it["path"], sr)[:max_samples]
        c_wav = normalize_waveform(clean)
        n_meta = noise_manifest["train"][int(rng.integers(0, len(noise_manifest["train"])))]
        noise = load_audio_16k(n_meta["path"], sr)
        n_wav = normalize_waveform(mix_noise_at_snr(clean, noise, float(rng.uniform(0.0, 20.0)), rng))

        for wav in (c_wav, n_wav):
            f_b = extract_features(base_model, wav, device)
            f_d = extract_features(dehubert_model, wav, device)
            ph_seq = parse_lab_file(it["lab_path"], f_b.shape[0])
            tgt = torch.tensor([ph2id.get(p, 0) for p in ph_seq], dtype=torch.long)
            base_feats.append(f_b)
            de_feats.append(f_d)
            train_targets.append(tgt)

    print("Training phoneme linear probes...")
    probe_base = train_linear_probe(base_feats, train_targets, len(ph_list))
    probe_de = train_linear_probe(de_feats, train_targets, len(ph_list))

    eval_conditions = [
        ("Clean", None, None),
        ("ID_free_sound", noise_manifest["val_id"], 0.0),
        ("ID_free_sound", noise_manifest["val_id"], 10.0),
        ("ID_free_sound", noise_manifest["val_id"], 20.0),
        ("OOD_sound_bible", noise_manifest["test_ood"], 0.0),
        ("OOD_sound_bible", noise_manifest["test_ood"], 10.0),
        ("OOD_sound_bible", noise_manifest["test_ood"], 20.0),
    ]

    rows = []
    for cond_name, pool, snr in eval_conditions:
        b_acc, b_per = eval_probe(
            probe_base, base_model, val_items, pool, snr, ph2id, id2ph, sr, max_samples, rng, device
        )
        d_acc, d_per = eval_probe(
            probe_de, dehubert_model, val_items, pool, snr, ph2id, id2ph, sr, max_samples, rng, device
        )
        row = {
            "condition": cond_name,
            "snr_db": "clean" if snr is None else snr,
            "base_frame_acc": b_acc,
            "dehubert_frame_acc": d_acc,
            "base_per": b_per,
            "dehubert_per": d_per,
        }
        rows.append(row)
        print(row)

    out_csv = results_dir / "downstream_phoneme_eval.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (results_dir / "downstream_phoneme_eval.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved downstream evaluation to {out_csv}")


if __name__ == "__main__":
    main()
