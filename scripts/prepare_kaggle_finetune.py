"""Prepare a balanced multi-track + voicing + folk MIDI corpus for Kaggle T4 x2 fine-tuning.

Downloads and curates clean symbolic MIDI sources directly on Kaggle (or locally),
then builds ``vocab_size=852`` FIM-ready binary shards via ``midimaster.data_pipeline``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import symusic
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.data_pipeline import build_tokenized_dataset, download_datasets


def _download_commu(raw_dir: Path) -> Path | None:
    """Clone POZAlabs/ComMU-code and run its dataset download script if needed."""
    commu_dir = raw_dir / "commu"
    midi_hits = list(commu_dir.rglob("*.mid")) if commu_dir.exists() else []
    if len(midi_hits) >= 1000:
        print(f"[ComMU] Reusing {len(midi_hits)} MIDI files in {commu_dir}")
        return commu_dir

    repo_dir = raw_dir / "_commu_repo"
    if not repo_dir.exists():
        print("[ComMU] Cloning POZAlabs/ComMU-code...")
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/POZAlabs/ComMU-code.git", str(repo_dir)],
            check=False,
        )
        if res.returncode != 0:
            print("[ComMU] Warning: git clone failed; skipping ComMU.")
            return None

    dl_script = repo_dir / "dataset" / "download.sh"
    if dl_script.exists():
        print("[ComMU] Running dataset/download.sh...")
        subprocess.run(["bash", str(dl_script)], cwd=str(repo_dir / "dataset"), check=False)

    commu_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in repo_dir.rglob("*.mid"):
        dst = commu_dir / f"{copied:06d}_{src.name}"
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        copied += 1
    if copied == 0:
        print("[ComMU] Warning: no .mid files found after download.sh; skipping ComMU.")
        return None
    print(f"[ComMU] Prepared {copied} MIDI files in {commu_dir}")
    return commu_dir


def _stream_gigamidi_multitrack(raw_dir: Path, max_songs: int, min_tracks: int = 3) -> Path | None:
    """Stream a curated multi-track subset from Metacreation/GigaMIDI on HuggingFace."""
    if max_songs <= 0:
        return None
    out_dir = raw_dir / "gigamidi_curated"
    existing = list(out_dir.glob("*.mid")) if out_dir.exists() else []
    if len(existing) >= max_songs:
        print(f"[GigaMIDI] Reusing {len(existing)} MIDI files in {out_dir}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        print(f"[GigaMIDI] datasets library missing ({exc}); skipping.")
        return None

    print(f"[GigaMIDI] Streaming up to {max_songs} multi-track (>={min_tracks} tracks) MIDIs...")
    try:
        ds = load_dataset("Metacreation/GigaMIDI", "all-instruments-with-drums", split="train", streaming=True)
    except Exception as exc:
        print(f"[GigaMIDI] Skipping gated/unavailable dataset ({exc}).")
        return None
    saved = len(existing)
    scanned = 0
    for sample in ds:
        if saved >= max_songs or scanned >= max_songs * 12:
            break
        scanned += 1
        midi_bytes = sample.get("music")
        if not isinstance(midi_bytes, (bytes, bytearray)) or len(midi_bytes) < 64:
            continue
        try:
            score = symusic.Score.from_midi(bytes(midi_bytes))
        except Exception:
            continue
        non_empty_tracks = sum(1 for t in score.tracks if len(t.notes) >= 8)
        total_notes = sum(len(t.notes) for t in score.tracks)
        if non_empty_tracks < min_tracks or total_notes < 48:
            continue
        out_path = out_dir / f"giga_{saved:06d}.mid"
        out_path.write_bytes(bytes(midi_bytes))
        saved += 1
        if saved % 500 == 0:
            print(f"[GigaMIDI] Saved {saved}/{max_songs} (scanned {scanned})...")
    print(f"[GigaMIDI] Finished with {saved} curated multi-track MIDIs in {out_dir}")
    return out_dir if saved > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kaggle T4 x2 fine-tuning dataset (vocab_size=852)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--work-dir", default="/kaggle/working/midimaster_data")
    parser.add_argument("--custom-dir", default=None, help="Optional extra MIDI folder (e.g. Kaggle Input dataset)")
    parser.add_argument("--max-gigamidi", type=int, default=4000, help="Max curated multi-track songs from GigaMIDI (requires HF_TOKEN)")
    parser.add_argument("--max-midicaps", type=int, default=3000, help="Max ungated MidiCaps songs to include")
    parser.add_argument("--skip-commu", action="store_true")
    parser.add_argument("--fim-prob", type=float, default=0.55)
    parser.add_argument("--pitch-augment", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / args.config).read_text(encoding="utf-8"))
    dcfg = cfg["data"]

    work = Path(args.work_dir)
    raw_dir = work / "raw"
    proc_dir = work / "processed"
    hf_cache = work / "hf_cache"
    os.environ["HF_HOME"] = str(hf_cache)

    base_sources = ["pop909", "chinese_folk"]
    if args.max_midicaps > 0:
        base_sources.append("midicaps")

    source_dirs: Dict[str, Path] = download_datasets(
        raw_dir=raw_dir,
        hf_cache=hf_cache,
        sources=tuple(base_sources),
        extract_midicaps_limit=args.max_midicaps if args.max_midicaps > 0 else None,
    )

    if not args.skip_commu:
        commu_dir = _download_commu(raw_dir)
        if commu_dir is not None:
            source_dirs["commu"] = commu_dir

    giga_dir = _stream_gigamidi_multitrack(raw_dir, max_songs=args.max_gigamidi)
    if giga_dir is not None:
        source_dirs["gigamidi"] = giga_dir

    if args.custom_dir:
        cpath = Path(args.custom_dir)
        if cpath.exists():
            source_dirs["custom"] = cpath
        else:
            print(f"[Custom] Warning: {cpath} not found; skipping.")

    print("[Dataset] Building tokenized shards from sources:", {k: str(v) for k, v in source_dirs.items()})
    build_tokenized_dataset(
        source_dirs=source_dirs,
        processed_dir=proc_dir,
        chunk_bars=int(dcfg["chunk_bars"]),
        stride_bars=int(dcfg["chunk_stride_bars"]),
        max_chunks_per_song=int(dcfg["max_chunks_per_song"]),
        max_chunk_tokens=int(dcfg["max_chunk_tokens"]),
        max_tracks_per_song=int(dcfg["max_tracks_per_song"]),
        min_notes_per_song=int(dcfg["min_notes_per_song"]),
        min_bars_per_song=int(dcfg["min_bars_per_song"]),
        fim_probability=float(args.fim_prob),
        val_split_ratio=float(dcfg["val_split_ratio"]),
        pitch_augment_range=int(args.pitch_augment),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
