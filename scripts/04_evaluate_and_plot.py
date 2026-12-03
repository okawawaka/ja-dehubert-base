"""Evaluate noise invariance (cosine similarity, L2) and generate t-SNE & training plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.manifold import TSNE
from tqdm import tqdm
from transformers import HubertModel

from audio_utils import load_audio_16k, mix_noise_at_snr, normalize_waveform


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def get_hidden(model: HubertModel, wav: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
    return model(tensor).last_hidden_state.squeeze(0).cpu()


def plot_training_curves(log_csv: Path, out_png: Path) -> None:
    if not log_csv.exists():
        return
    steps_tr, loss_tr, hb_tr, cc_tr, sc_tr = [], [], [], [], []
    steps_va, loss_va = [], []
    with log_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                steps_tr.append(int(row["step"]))
                loss_tr.append(float(row["loss"]))
                hb_tr.append(float(row["loss_hb"]))
                cc_tr.append(float(row["loss_cc"]))
                sc_tr.append(float(row["loss_sc"]))
            elif row["split"] == "val":
                steps_va.append(int(row["step"]))
                loss_va.append(float(row["loss"]))

    if not steps_tr:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(steps_tr, loss_tr, label="Train Total Loss")
    if steps_va:
        axes[0].plot(steps_va, loss_va, "o-", label="Val Total Loss")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Step")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps_tr, hb_tr, label="L_HB (HuBERT)")
    axes[1].plot(steps_tr, cc_tr, label="L_CC (Cross-Corr)")
    axes[1].plot(steps_tr, sc_tr, label="L_SC (Self-Corr)")
    axes[1].set_title("Component Losses")
    axes[1].set_xlabel("Step")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dehubert_config.yaml"))
    parser.add_argument("--num-eval-utts", type=int, default=60)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    cfg = load_config(args.config)
    root = args.config.resolve().parent.parent
    cache_dir = root / cfg["paths"]["data_cache"]
    results_dir = root / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_training_curves(results_dir / "train_log.csv", results_dir / "training_curves.png")

    val_items = json.loads((cache_dir / "manifest_val.json").read_text(encoding="utf-8"))[: args.num_eval_utts]
    noise_manifest = json.loads((cache_dir / "noise_manifest.json").read_text(encoding="utf-8"))
    musan_root = root / cfg["paths"]["musan_root"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = HubertModel.from_pretrained(str(root / cfg["paths"]["base_model"])).to(device).eval()
    dehubert_model = HubertModel.from_pretrained(str(root / cfg["paths"]["output_dir"])).to(device).eval()

    rng = np.random.default_rng(cfg["training"]["seed"])
    sr = cfg["data"]["sample_rate"]
    max_samples = int(cfg["data"]["max_audio_sec"] * sr)

    # 1. Noise invariance evaluation across SNRs and ID/OOD noises
    conditions = [
        ("ID_free_sound", noise_manifest["val_id"], [0.0, 10.0, 20.0]),
        ("OOD_sound_bible", noise_manifest["test_ood"], [0.0, 10.0, 20.0]),
    ]

    summary_rows = []
    for cond_name, noise_pool, snrs in conditions:
        for snr in snrs:
            base_cos, de_cos = [], []
            base_l2, de_l2 = [], []
            for it in tqdm(val_items, desc=f"Eval {cond_name} SNR={snr}dB"):
                clean = load_audio_16k(it["path"], sr)[:max_samples]
                n_meta = noise_pool[int(rng.integers(0, len(noise_pool)))]
                noise = load_audio_16k(n_meta["path"], sr)

                c_norm = normalize_waveform(clean)
                n_norm = normalize_waveform(mix_noise_at_snr(clean, noise, snr, rng))

                h_base_c = get_hidden(base_model, c_norm, device)
                h_base_n = get_hidden(base_model, n_norm, device)
                h_de_c = get_hidden(dehubert_model, c_norm, device)
                h_de_n = get_hidden(dehubert_model, n_norm, device)

                base_cos.append(float(F.cosine_similarity(h_base_c, h_base_n, dim=-1).mean()))
                de_cos.append(float(F.cosine_similarity(h_de_c, h_de_n, dim=-1).mean()))
                base_l2.append(float(torch.norm(h_base_c - h_base_n, dim=-1).mean()))
                de_l2.append(float(torch.norm(h_de_c - h_de_n, dim=-1).mean()))

            summary_rows.append(
                {
                    "condition": cond_name,
                    "snr_db": snr,
                    "base_cos_sim": round(float(np.mean(base_cos)), 4),
                    "dehubert_cos_sim": round(float(np.mean(de_cos)), 4),
                    "base_l2_dist": round(float(np.mean(base_l2)), 4),
                    "dehubert_l2_dist": round(float(np.mean(de_l2)), 4),
                }
            )

    eval_csv = results_dir / "evaluation_summary.csv"
    with eval_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. t-SNE visualization (3 noise categories at 0 dB, inspired by Fig. 2 of Ng et al. 2023)
    noise_types = {
        "free-sound": noise_manifest["val_id"],
        "sound-bible": noise_manifest["test_ood"],
        "music": [{"path": str(p)} for p in sorted((musan_root / "music").rglob("*.wav"))[:30]],
    }
    tsne_utts = val_items[:30]
    base_vecs, de_vecs, labels = [], [], []
    for n_label, n_pool in noise_types.items():
        if not n_pool:
            continue
        for it in tsne_utts:
            clean = load_audio_16k(it["path"], sr)[:max_samples]
            n_meta = n_pool[int(rng.integers(0, len(n_pool)))]
            noise = load_audio_16k(n_meta["path"], sr)
            noisy = normalize_waveform(mix_noise_at_snr(clean, noise, 0.0, rng))
            base_vecs.append(get_hidden(base_model, noisy, device).mean(dim=0).numpy())
            de_vecs.append(get_hidden(dehubert_model, noisy, device).mean(dim=0).numpy())
            labels.append(n_label)

    base_emb = TSNE(n_components=2, random_state=42, perplexity=min(20, len(base_vecs) - 1)).fit_transform(
        np.stack(base_vecs)
    )
    de_emb = TSNE(n_components=2, random_state=42, perplexity=min(20, len(de_vecs) - 1)).fit_transform(
        np.stack(de_vecs)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"free-sound": "#1f77b4", "sound-bible": "#ff7f0e", "music": "#2ca02c"}
    for title, emb, ax in [
        ("japanese-hubert-base (0 dB)", base_emb, axes[0]),
        ("JA-deHuBERT (0 dB)", de_emb, axes[1]),
    ]:
        for lbl in sorted(set(labels)):
            idx = [i for i, l in enumerate(labels) if l == lbl]
            ax.scatter(emb[idx, 0], emb[idx, 1], label=lbl, alpha=0.75, c=colors.get(lbl, "gray"))
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(results_dir / "tsne_comparison.png", dpi=150)
    plt.close(fig)
    print("Evaluation and plotting complete.")


if __name__ == "__main__":
    main()
