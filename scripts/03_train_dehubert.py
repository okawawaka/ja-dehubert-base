"""Continual pre-training of japanese-hubert-base using improved deHuBERT (warmup, teacher consistency, AMP)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import HubertModel
from transformers.models.hubert.modeling_hubert import _compute_mask_indices

from audio_utils import load_audio_16k, mix_noise_at_snr, normalize_waveform


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DeHuBERTDataset(Dataset):
    """Generates clean utterance + noisy utterance pairs (x_clean, x1, x2) with pseudo-labels."""

    def __init__(
        self,
        items: list[dict],
        noises: list[dict],
        codes_dir: Path,
        sample_rate: int,
        max_audio_sec: float,
        snr_min: float,
        snr_max: float,
        seed: int = 42,
    ) -> None:
        self.items = [it for it in items if (codes_dir / f"{it['utt_id']}.npy").exists()]
        self.noises = noises
        self.codes_dir = codes_dir
        self.sample_rate = sample_rate
        self.max_samples = int(max_audio_sec * sample_rate)
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        clean = load_audio_16k(it["path"], self.sample_rate)
        codes = np.load(self.codes_dir / f"{it['utt_id']}.npy").astype(np.int64)

        if len(clean) > self.max_samples:
            clean = clean[: self.max_samples]
            max_frames = max(1, (self.max_samples - 80) // 320)
            codes = codes[:max_frames]

        n1_meta, n2_meta = self.rng.choice(self.noises, size=2, replace=False)
        n1 = load_audio_16k(n1_meta["path"], self.sample_rate)
        n2 = load_audio_16k(n2_meta["path"], self.sample_rate)
        snr1 = float(self.rng.uniform(self.snr_min, self.snr_max))
        snr2 = float(self.rng.uniform(self.snr_min, self.snr_max))

        x_clean = normalize_waveform(clean)
        x1 = normalize_waveform(mix_noise_at_snr(clean, n1, snr1, self.rng))
        x2 = normalize_waveform(mix_noise_at_snr(clean, n2, snr2, self.rng))
        return {
            "x_clean": torch.from_numpy(x_clean),
            "x1": torch.from_numpy(x1),
            "x2": torch.from_numpy(x2),
            "codes": torch.from_numpy(codes),
        }


def collate_fn(batch: list[dict]) -> dict:
    max_wav = max(b["x1"].shape[0] for b in batch)
    max_code = max(b["codes"].shape[0] for b in batch)
    bsz = len(batch)

    x_clean = torch.zeros((bsz, max_wav), dtype=torch.float32)
    x1 = torch.zeros((bsz, max_wav), dtype=torch.float32)
    x2 = torch.zeros((bsz, max_wav), dtype=torch.float32)
    attn_mask = torch.zeros((bsz, max_wav), dtype=torch.long)
    codes = torch.full((bsz, max_code), -100, dtype=torch.long)

    for i, b in enumerate(batch):
        wlen = b["x1"].shape[0]
        clen = b["codes"].shape[0]
        x_clean[i, :wlen] = b["x_clean"]
        x1[i, :wlen] = b["x1"]
        x2[i, :wlen] = b["x2"]
        attn_mask[i, :wlen] = 1
        codes[i, :clen] = b["codes"]

    return {
        "x_clean": x_clean,
        "x1": x1,
        "x2": x2,
        "attention_mask": attn_mask,
        "codes": codes,
    }


def barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor, lambda_offdiag: float) -> torch.Tensor:
    """Compute empirical cross/self-correlation loss pushing C toward identity matrix."""
    z1_norm = z1 / (torch.sqrt((z1 ** 2).sum(dim=0, keepdim=True)) + 1e-8)
    z2_norm = z2 / (torch.sqrt((z2 ** 2).sum(dim=0, keepdim=True)) + 1e-8)
    c = torch.matmul(z1_norm.T, z2_norm)
    diag = torch.diagonal(c)
    inv_loss = ((1.0 - diag) ** 2).sum()
    off_diag_loss = (c ** 2).sum() - (diag ** 2).sum()
    return inv_loss + lambda_offdiag * off_diag_loss


class DeHuBERTModel(nn.Module):
    """HuBERT augmented with CC and SC linear projection blocks."""

    def __init__(self, base_model_path: str, n_clusters: int, cc_dim: int, sc_dim: int) -> None:
        super().__init__()
        self.hubert = HubertModel.from_pretrained(base_model_path)
        cnn_dim = self.hubert.config.conv_dim[-1]
        hidden_dim = self.hubert.config.hidden_size
        self.cc_proj = nn.Linear(cnn_dim, cc_dim)
        self.sc_proj = nn.Linear(hidden_dim, sc_dim)
        self.code_head = nn.Linear(hidden_dim, n_clusters)

    def set_hubert_trainable(self, trainable: bool) -> None:
        for param in self.hubert.parameters():
            param.requires_grad = trainable


def compute_losses(
    model: DeHuBERTModel,
    teacher: HubertModel | None,
    batch: dict,
    cfg: dict,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    x_clean = batch["x_clean"].to(device)
    x1 = batch["x1"].to(device)
    x2 = batch["x2"].to(device)
    attn_mask = batch["attention_mask"].to(device)
    codes = batch["codes"].to(device)

    input_lengths = attn_mask.sum(dim=-1)
    out_lengths = model.hubert._get_feat_extract_output_lengths(input_lengths)
    bsz = x1.shape[0]

    feat1_cnn = model.hubert.feature_extractor(x1).transpose(1, 2)
    feat2_cnn = model.hubert.feature_extractor(x2).transpose(1, 2)
    seq_len = feat1_cnn.shape[1]

    valid_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    for i in range(bsz):
        valid_mask[i, : int(out_lengths[i])] = True

    mask_np = _compute_mask_indices(
        shape=(bsz, seq_len),
        mask_prob=cfg["training"]["mask_time_prob"],
        mask_length=cfg["training"]["mask_time_length"],
        attention_mask=valid_mask.long(),
        min_masks=2,
    )
    mask_time_indices = torch.from_numpy(mask_np).to(device)

    out1 = model.hubert(x1, attention_mask=attn_mask, mask_time_indices=mask_time_indices).last_hidden_state
    out2 = model.hubert(x2, attention_mask=attn_mask, mask_time_indices=mask_time_indices).last_hidden_state

    # 1. HuBERT masked prediction loss (L_HB)
    min_t = min(seq_len, codes.shape[1])
    codes_aligned = codes[:, :min_t]
    hb_mask = mask_time_indices[:, :min_t] & (codes_aligned != -100)
    if hb_mask.any():
        logits1 = model.code_head(out1[:, :min_t][hb_mask])
        logits2 = model.code_head(out2[:, :min_t][hb_mask])
        targets = codes_aligned[hb_mask]
        loss_hb = 0.5 * (F.cross_entropy(logits1, targets) + F.cross_entropy(logits2, targets))
    else:
        loss_hb = torch.tensor(0.0, device=device)

    # 2. Barlow Twins CC & SC losses
    valid_cnn1 = feat1_cnn[valid_mask]
    valid_cnn2 = feat2_cnn[valid_mask]
    valid_z1 = out1[valid_mask]

    n_valid = valid_cnn1.shape[0]
    n_sample = min(cfg["training"]["n_sample_frames"], n_valid)
    perm = torch.randperm(n_valid, device=device)[:n_sample]

    y1 = model.cc_proj(valid_cnn1[perm])
    y2 = model.cc_proj(valid_cnn2[perm])
    pz = model.sc_proj(valid_z1[perm])

    lam = cfg["training"]["lambda_offdiag"]
    loss_cc = barlow_twins_loss(y1, y2, lam)
    loss_sc = barlow_twins_loss(pz, pz, lam)

    # 3. Teacher-Student Clean Consistency loss (L_cons)
    gamma = float(cfg["training"].get("gamma_consistency", 0.0))
    if teacher is not None and gamma > 0.0:
        with torch.no_grad():
            z_clean = teacher(x_clean, attention_mask=attn_mask).last_hidden_state
        z_c = z_clean[valid_mask]
        z_1 = out1[valid_mask]
        z_2 = out2[valid_mask]
        cos_loss = 0.5 * (
            (1.0 - F.cosine_similarity(z_1, z_c, dim=-1)).mean()
            + (1.0 - F.cosine_similarity(z_2, z_c, dim=-1)).mean()
        )
        mse_loss = 0.5 * (F.mse_loss(z_1, z_c) + F.mse_loss(z_2, z_c))
        # Scale consistency loss to be commensurate with correlation losses
        loss_cons = 500.0 * cos_loss + 200.0 * mse_loss
    else:
        loss_cons = torch.tensor(0.0, device=device)

    alpha = cfg["training"]["alpha"]
    beta = cfg["training"]["beta"]
    total_loss = loss_hb + alpha * loss_cc + beta * loss_sc + gamma * loss_cons

    metrics = {
        "loss": float(total_loss.item()),
        "loss_hb": float(loss_hb.item()),
        "loss_cc": float(loss_cc.item()),
        "loss_sc": float(loss_sc.item()),
        "loss_cons": float(loss_cons.item()),
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate(
    model: DeHuBERTModel,
    teacher: HubertModel | None,
    val_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    max_batches: int = 8,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "loss_hb": 0.0, "loss_cc": 0.0, "loss_sc": 0.0, "loss_cons": 0.0}
    count = 0
    for batch in val_loader:
        _, m = compute_losses(model, teacher, batch, cfg, device)
        for k in totals:
            totals[k] += m[k]
        count += 1
        if count >= max_batches:
            break
    model.train()
    return {k: v / max(1, count) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dehubert_config.yaml"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    cfg = load_config(args.config)
    root = args.config.resolve().parent.parent
    cache_dir = root / cfg["paths"]["data_cache"]
    output_dir = root / cfg["paths"]["output_dir"]
    results_dir = root / cfg["paths"]["results_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["training"]["seed"])
    np.random.seed(cfg["training"]["seed"])

    train_items = json.loads((cache_dir / "manifest_train.json").read_text(encoding="utf-8"))
    val_items = json.loads((cache_dir / "manifest_val.json").read_text(encoding="utf-8"))
    noise_manifest = json.loads((cache_dir / "noise_manifest.json").read_text(encoding="utf-8"))

    codes_dir = cache_dir / "codes"
    train_ds = DeHuBERTDataset(
        train_items,
        noise_manifest["train"],
        codes_dir,
        cfg["data"]["sample_rate"],
        cfg["data"]["max_audio_sec"],
        cfg["data"]["snr_min"],
        cfg["data"]["snr_max"],
        seed=cfg["training"]["seed"],
    )
    val_ds = DeHuBERTDataset(
        val_items,
        noise_manifest["val_id"],
        codes_dir,
        cfg["data"]["sample_rate"],
        cfg["data"]["max_audio_sec"],
        cfg["data"]["snr_min"],
        cfg["data"]["snr_max"],
        seed=cfg["training"]["seed"] + 1,
    )
    print(f"Dataset ready: train={len(train_ds)}, val={len(val_ds)}")

    num_workers = int(cfg["training"].get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    base_model_path = str(root / cfg["paths"]["base_model"])
    model = DeHuBERTModel(
        base_model_path=base_model_path,
        n_clusters=cfg["kmeans"]["n_clusters"],
        cc_dim=cfg["model"]["cc_proj_dim"],
        sc_dim=cfg["model"]["sc_proj_dim"],
    ).to(device)

    teacher = None
    if float(cfg["training"].get("gamma_consistency", 0.0)) > 0.0:
        teacher = HubertModel.from_pretrained(base_model_path).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad = False

    warmup_steps = int(cfg["training"].get("warmup_steps", 0))
    if warmup_steps > 0:
        model.set_hubert_trainable(False)
        print(f"Stage 1 (Head-first warmup): freezing HuBERT backbone for {warmup_steps} steps.")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.hubert.parameters(), "lr": cfg["training"]["learning_rate"]},
            {"params": model.cc_proj.parameters(), "lr": cfg["training"].get("head_warmup_lr", 5e-4)},
            {"params": model.sc_proj.parameters(), "lr": cfg["training"].get("head_warmup_lr", 5e-4)},
            {"params": model.code_head.parameters(), "lr": cfg["training"].get("head_warmup_lr", 5e-4)},
        ],
        weight_decay=cfg["training"]["weight_decay"],
    )

    max_steps = args.max_steps if args.max_steps is not None else cfg["training"]["max_steps"]
    grad_accum = cfg["training"]["grad_accum_steps"]
    log_path = results_dir / "train_log.csv"

    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["step", "split", "loss", "loss_hb", "loss_cc", "loss_sc", "loss_cons", "elapsed_sec"]
        )

    model.train()
    optimizer.zero_grad()
    step = 0
    micro_step = 0
    running = {"loss": 0.0, "loss_hb": 0.0, "loss_cc": 0.0, "loss_sc": 0.0, "loss_cons": 0.0}
    best_val_loss = float("inf")
    t0 = time.time()

    while step < max_steps:
        for batch in train_loader:
            if step == warmup_steps and warmup_steps > 0:
                model.set_hubert_trainable(True)
                print(f"Stage 2 (Step {step}): unfroze HuBERT backbone.")

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, m = compute_losses(model, teacher, batch, cfg, device)

            scaler.scale(loss / grad_accum).backward()
            for k in running:
                running[k] += m[k] / grad_accum
            micro_step += 1

            if micro_step % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

                if step % cfg["training"]["log_interval"] == 0:
                    avg = {k: v / cfg["training"]["log_interval"] for k, v in running.items()}
                    elapsed = time.time() - t0
                    print(
                        f"[step {step}/{max_steps}] loss={avg['loss']:.2f} "
                        f"(hb={avg['loss_hb']:.3f}, cc={avg['loss_cc']:.1f}, "
                        f"sc={avg['loss_sc']:.1f}, cons={avg['loss_cons']:.1f}) "
                        f"elapsed={elapsed:.1f}s"
                    )
                    with log_path.open("a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow(
                            [
                                step,
                                "train",
                                avg["loss"],
                                avg["loss_hb"],
                                avg["loss_cc"],
                                avg["loss_sc"],
                                avg["loss_cons"],
                                round(elapsed, 1),
                            ]
                        )
                    running = {k: 0.0 for k in running}

                if step % cfg["training"]["eval_interval"] == 0 or step == max_steps:
                    val_m = evaluate(model, teacher, val_loader, cfg, device)
                    elapsed = time.time() - t0
                    print(
                        f"[VAL step {step}] loss={val_m['loss']:.2f} "
                        f"(hb={val_m['loss_hb']:.3f}, cc={val_m['loss_cc']:.1f}, "
                        f"sc={val_m['loss_sc']:.1f}, cons={val_m['loss_cons']:.1f})"
                    )
                    with log_path.open("a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow(
                            [
                                step,
                                "val",
                                val_m["loss"],
                                val_m["loss_hb"],
                                val_m["loss_cc"],
                                val_m["loss_sc"],
                                val_m["loss_cons"],
                                round(elapsed, 1),
                            ]
                        )
                    # Save best checkpoint after warmup finishes (or if no warmup)
                    if step >= warmup_steps and val_m["loss"] < best_val_loss:
                        best_val_loss = val_m["loss"]
                        model.hubert.save_pretrained(str(output_dir))
                        print(f"Saved best JA-deHuBERT checkpoint to {output_dir}")

                if step >= max_steps:
                    break

    if not (output_dir / "config.json").exists():
        model.hubert.save_pretrained(str(output_dir))
    print(f"Training complete. Best val loss: {best_val_loss:.2f}")


if __name__ == "__main__":
    main()
