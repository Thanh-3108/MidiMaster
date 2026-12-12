"""CLI to download multi-instrument MIDI corpora and build chunked binary training shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.data_pipeline import build_tokenized_dataset, download_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and tokenize MIDI datasets for Midi Master")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["pop909", "chinese_folk", "midicaps"],
        choices=["pop909", "chinese_folk", "midicaps"],
    )
    parser.add_argument("--extract-midicaps-limit", type=int, default=None, help="Max MidiCaps files to extract (None=all)")
    parser.add_argument("--max-midicaps-tokenize", type=int, default=None, help="Max MidiCaps files to tokenize")
    parser.add_argument("--custom-dir", type=str, default=None, help="Optional local folder of extra .mid files")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = cfg["data"]

    source_dirs = download_datasets(
        raw_dir=cfg["paths"]["raw_dir"],
        hf_cache=cfg["paths"]["hf_cache"],
        sources=args.sources,
        extract_midicaps_limit=args.extract_midicaps_limit,
    )
    if args.custom_dir:
        source_dirs["custom"] = Path(args.custom_dir)

    max_per_src = {}
    if args.max_midicaps_tokenize:
        max_per_src["midicaps"] = args.max_midicaps_tokenize

    build_tokenized_dataset(
        source_dirs=source_dirs,
        processed_dir=cfg["paths"]["processed_dir"],
        chunk_bars=int(dcfg["chunk_bars"]),
        stride_bars=int(dcfg["chunk_stride_bars"]),
        max_chunks_per_song=int(dcfg["max_chunks_per_song"]),
        max_chunk_tokens=int(dcfg["max_chunk_tokens"]),
        max_tracks_per_song=int(dcfg["max_tracks_per_song"]),
        min_notes_per_song=int(dcfg["min_notes_per_song"]),
        min_bars_per_song=int(dcfg["min_bars_per_song"]),
        fim_probability=float(dcfg["fim_probability"]),
        val_split_ratio=float(dcfg["val_split_ratio"]),
        pitch_augment_range=int(dcfg["pitch_augment_range"]),
        max_files_per_source=max_per_src or None,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
