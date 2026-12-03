"""Prepare train/val audio manifests for JVS (with lab paths) and noise manifests for MUSAN."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import soundfile as sf
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_jvs_utterances(
    jvs_root: Path,
    subsets: list[str],
    num_train_speakers: int,
    min_sec: float,
) -> tuple[list[dict], list[dict]]:
    speakers = sorted(
        d.name for d in jvs_root.iterdir() if d.is_dir() and d.name.startswith("jvs")
    )
    train_spk = set(speakers[:num_train_speakers])
    train_items: list[dict] = []
    val_items: list[dict] = []

    for spk in speakers:
        spk_dir = jvs_root / spk
        target = train_items if spk in train_spk else val_items
        for subset in subsets:
            wav_dir = spk_dir / subset / "wav24kHz16bit"
            lab_dir = spk_dir / subset / "lab" / "mon"
            if not wav_dir.exists():
                continue
            for wav_path in sorted(wav_dir.glob("*.wav")):
                info = sf.info(str(wav_path))
                if info.duration < min_sec:
                    continue
                lab_path = lab_dir / f"{wav_path.stem}.lab"
                target.append(
                    {
                        "utt_id": f"{spk}_{subset}_{wav_path.stem}",
                        "speaker": spk,
                        "subset": subset,
                        "path": str(wav_path),
                        "lab_path": str(lab_path) if lab_path.exists() else "",
                        "sample_rate": info.samplerate,
                        "duration": round(info.duration, 4),
                    }
                )
    return train_items, val_items


def collect_musan_noises(
    musan_root: Path,
    include_music_speech: bool,
    seed: int,
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    noise_root = musan_root / "noise"
    free_sound = sorted((noise_root / "free-sound").rglob("*.wav"))
    sound_bible = sorted((noise_root / "sound-bible").rglob("*.wav"))

    rng.shuffle(free_sound)
    n_free = len(free_sound)
    train_free = free_sound[: int(n_free * 0.85)]
    val_free = free_sound[int(n_free * 0.85) :]

    def to_records(paths: list[Path], category: str) -> list[dict]:
        records = []
        for p in paths:
            info = sf.info(str(p))
            records.append(
                {
                    "noise_id": f"{category}_{p.stem}",
                    "category": category,
                    "path": str(p),
                    "sample_rate": info.samplerate,
                    "duration": round(info.duration, 4),
                }
            )
        return records

    train_records = to_records(train_free, "free-sound")
    if include_music_speech:
        music_files = sorted((musan_root / "music").rglob("*.wav"))
        speech_files = sorted((musan_root / "speech").rglob("*.wav"))
        rng.shuffle(music_files)
        rng.shuffle(speech_files)
        # Include 85% of music and speech in training noise pool for diversity
        train_records.extend(to_records(music_files[: int(len(music_files) * 0.85)], "music"))
        train_records.extend(to_records(speech_files[: int(len(speech_files) * 0.85)], "speech"))

    return {
        "train": train_records,
        "val_id": to_records(val_free, "free-sound"),
        "test_ood": to_records(sound_bible, "sound-bible"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dehubert_config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = args.config.resolve().parent.parent
    jvs_root = root / cfg["paths"]["jvs_root"]
    musan_root = root / cfg["paths"]["musan_root"]
    cache_dir = root / cfg["paths"]["data_cache"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_items, val_items = collect_jvs_utterances(
        jvs_root=jvs_root,
        subsets=cfg["data"]["jvs_subsets"],
        num_train_speakers=cfg["data"]["num_train_speakers"],
        min_sec=cfg["data"]["min_audio_sec"],
    )
    noise_manifest = collect_musan_noises(
        musan_root,
        include_music_speech=bool(cfg["data"].get("include_music_speech_noise", False)),
        seed=cfg["training"]["seed"],
    )

    (cache_dir / "manifest_train.json").write_text(
        json.dumps(train_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cache_dir / "manifest_val.json").write_text(
        json.dumps(val_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cache_dir / "noise_manifest.json").write_text(
        json.dumps(noise_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Prepared manifests: train={len(train_items)} utts, val={len(val_items)} utts, "
        f"noise_train={len(noise_manifest['train'])}, "
        f"noise_val_id={len(noise_manifest['val_id'])}, "
        f"noise_test_ood={len(noise_manifest['test_ood'])}"
    )


if __name__ == "__main__":
    main()
