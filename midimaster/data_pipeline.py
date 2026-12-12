"""Dataset downloader, normalizer, deduplicator, and length-bounded memmap shard builder."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import symusic
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm

from midimaster.instruments import get_instrument_name
from midimaster.tokenizer import MidiMasterTokenizer

CHINESE_FOLK_INSTRUMENTS: List[Tuple[int, str]] = [
    (110, "Erhu"),
    (107, "Guzheng"),
    (75, "Dizi"),
    (73, "Flute"),
    (40, "Violin"),
]


def download_datasets(
    raw_dir: str | Path,
    hf_cache: str | Path,
    sources: Sequence[str] = ("pop909", "chinese_folk", "midicaps"),
    extract_midicaps_limit: Optional[int] = None,
) -> Dict[str, Path]:
    """Download selected MIDI datasets into raw_dir on D: drive."""
    os.environ["HF_HOME"] = str(hf_cache)
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    downloaded: Dict[str, Path] = {}

    if "pop909" in sources:
        pop_dir = raw_path / "pop909_cl"
        if not (pop_dir / "POP909_chord_annotated").exists():
            print("[Download] Fetching Itsuki-music/POP909-CL-Dataset...")
            snapshot_download(
                repo_id="Itsuki-music/POP909-CL-Dataset",
                repo_type="dataset",
                local_dir=str(pop_dir),
                allow_patterns=["POP909_chord_annotated/*.mid"],
            )
        downloaded["pop909"] = pop_dir / "POP909_chord_annotated"

    if "chinese_folk" in sources:
        folk_dir = raw_path / "chinese_folk"
        if not folk_dir.exists():
            print("[Download] Cloning m-july/Anthology-of-Chinese-Folk-Songs-v251103...")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/m-july/Anthology-of-Chinese-Folk-Songs-v251103.git",
                    str(folk_dir),
                ],
                check=True,
            )
        downloaded["chinese_folk"] = folk_dir

    if "midicaps" in sources:
        mc_dir = raw_path / "midicaps"
        mc_dir.mkdir(parents=True, exist_ok=True)
        extracted_dir = mc_dir / "extracted"
        marker = extracted_dir / ".extract_done"
        if not marker.exists():
            tar_path = hf_hub_download(
                repo_id="amaai-lab/MidiCaps",
                filename="midicaps.tar.gz",
                repo_type="dataset",
                local_dir=str(mc_dir),
            )
            hf_hub_download(
                repo_id="amaai-lab/MidiCaps",
                filename="train.json",
                repo_type="dataset",
                local_dir=str(mc_dir),
            )
            extracted_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Extract] Extracting {tar_path} (limit={extract_midicaps_limit or 'ALL'})...")
            count = 0
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.lower().endswith((".mid", ".midi")):
                        continue
                    rel = Path(member.name)
                    out_file = extracted_dir / rel.name
                    if len(rel.parts) >= 2:
                        out_file = extracted_dir / rel.parts[-2] / rel.name
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    if not out_file.exists():
                        src = tf.extractfile(member)
                        if src is not None:
                            with open(out_file, "wb") as f:
                                f.write(src.read())
                    count += 1
                    if count % 10000 == 0:
                        print(f"  extracted {count} MIDI files...")
                    if extract_midicaps_limit and count >= extract_midicaps_limit:
                        break
            marker.write_text(f"{count}\n", encoding="utf-8")
            print(f"[Extract] Completed: {count} MIDI files extracted.")
        downloaded["midicaps"] = extracted_dir

    return downloaded


def _collect_midi_files(roots: Sequence[Tuple[str, Path]]) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for tag, root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".mid", ".midi"):
                items.append((tag, str(p)))
    return items


_WORKER_TOKENIZER: Optional[MidiMasterTokenizer] = None


def _init_worker() -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = MidiMasterTokenizer()


def _process_one_file(
    args: Tuple[Any, ...]
) -> Optional[Tuple[str, str, bool, List[List[int]], List[int]]]:
    """Parse, validate, deduplicate-hash, and chunk-tokenize one MIDI file."""
    (
        tag,
        path_str,
        is_val,
        chunk_bars,
        stride_bars,
        max_chunks,
        max_tokens,
        max_tracks,
        fim_prob,
        pitch_aug_count,
        pitch_aug_range,
        min_notes,
        min_bars,
    ) = args[:13]
    bar_span_fim_prob = float(args[13]) if len(args) > 13 else 0.5
    tok = _WORKER_TOKENIZER or MidiMasterTokenizer()

    try:
        raw_bytes = Path(path_str).read_bytes()
        if len(raw_bytes) < 64:
            return None
        md5 = hashlib.md5(raw_bytes).hexdigest()
        score = symusic.Score.from_midi(raw_bytes)
    except Exception:
        return None

    total_notes = sum(len(t.notes) for t in score.tracks)
    if total_notes < min_notes or not score.tracks:
        return None
    tpq = max(1, int(score.ticks_per_quarter))
    est_bars = max(1, int(score.end()) // (tpq * 4) + 1)
    if est_bars < min_bars:
        return None

    rng = random.Random(int(md5[:8], 16))
    # Fix Chinese folk instrumentation: explicitly set BOTH program and name
    if tag == "chinese_folk" and len(score.tracks) <= 2:
        for tr in score.tracks:
            if not tr.is_drum:
                gm_prog, inst_name = rng.choice(CHINESE_FOLK_INSTRUMENTS)
                tr.program = gm_prog
                if not tr.name:
                    tr.name = inst_name

    # Validation split stays clean & un-augmented (1 pass, no pitch-shift multiplication)
    seqs = tok.encode_score_chunks(
        score,
        pitch_shift=0,
        chunk_bars=chunk_bars,
        stride_bars=stride_bars,
        max_chunks=max_chunks,
        max_tokens=max_tokens,
        max_tracks=max_tracks,
        fim_prob=fim_prob,
        rng=rng,
        bar_span_fim_prob=bar_span_fim_prob,
    )
    if not seqs:
        return None

    if not is_val and pitch_aug_count > 0 and pitch_aug_range > 0:
        shifts = [s for s in range(-pitch_aug_range, pitch_aug_range + 1) if s != 0]
        for _ in range(pitch_aug_count):
            shift = rng.choice(shifts)
            aug_seqs = tok.encode_score_chunks(
                score,
                pitch_shift=shift,
                chunk_bars=chunk_bars,
                stride_bars=stride_bars,
                max_chunks=max_chunks,
                max_tokens=max_tokens,
                max_tracks=max_tracks,
                fim_prob=fim_prob,
                rng=rng,
                bar_span_fim_prob=bar_span_fim_prob,
            )
            seqs.extend(aug_seqs)

    inst_ids = {
        int(tok.vocab[t].split("_")[1])
        for s in seqs[:1]
        for t in s
        if tok.vocab[t].startswith("INST_")
    }
    return tag, md5, is_val, seqs, list(inst_ids)


def build_tokenized_dataset(
    source_dirs: Dict[str, Path],
    processed_dir: str | Path,
    chunk_bars: int = 12,
    stride_bars: int = 8,
    max_chunks_per_song: int = 4,
    max_chunk_tokens: int = 960,
    max_tracks_per_song: int = 15,
    min_notes_per_song: int = 16,
    min_bars_per_song: int = 3,
    fim_probability: float = 0.35,
    bar_span_fim_probability: float = 0.5,
    val_split_ratio: float = 0.03,
    pitch_augment_range: int = 5,
    max_files_per_source: Optional[Dict[str, int]] = None,
    upsample_factors: Optional[Dict[str, int]] = None,
    workers: int = 12,
) -> Dict[str, object]:
    """Tokenize MIDI sources into length-bounded train.bin/val.bin + document offset indices."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MidiMasterTokenizer()
    rng = random.Random(1337)

    # Collect per source, split train/val cleanly, then interleave across sources
    all_tasks = []
    upsample_factors = upsample_factors or {"chinese_folk": 3, "pop909": 2, "custom": 3}

    for tag, root in source_dirs.items():
        found = _collect_midi_files([(tag, root)])
        rng.shuffle(found)
        if max_files_per_source and tag in max_files_per_source:
            found = found[: max_files_per_source[tag]]
        print(f"[Data] Source '{tag}': {len(found):,} MIDI files queued")
        aug_n = max(0, upsample_factors.get(tag, 1) - 1)
        for _, p in found:
            is_val = rng.random() < val_split_ratio
            all_tasks.append(
                (
                    tag,
                    p,
                    is_val,
                    chunk_bars,
                    stride_bars,
                    max_chunks_per_song,
                    max_chunk_tokens,
                    max_tracks_per_song,
                    fim_probability,
                    0 if is_val else aug_n,
                    pitch_augment_range,
                    min_notes_per_song,
                    min_bars_per_song,
                    bar_span_fim_probability,
                )
            )

    # Shuffle across all sources so train.bin/val.bin are homogeneously mixed
    rng.shuffle(all_tasks)

    seen_md5 = set()
    inst_counter: Counter[int] = Counter()
    source_songs: Counter[str] = Counter()
    train_offsets: List[Tuple[int, int]] = []
    val_offsets: List[Tuple[int, int]] = []
    train_lengths: List[int] = []
    val_lengths: List[int] = []
    train_fim = 0
    val_fim = 0

    train_bin_path = out_dir / "train.bin"
    val_bin_path = out_dir / "val.bin"

    with open(train_bin_path, "wb") as f_train, open(val_bin_path, "wb") as f_val:
        train_cursor = 0
        val_cursor = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for res in tqdm(ex.map(_process_one_file, all_tasks, chunksize=32), total=len(all_tasks), desc="Tokenizing MIDI"):
                if res is None:
                    continue
                tag, md5, is_val, seqs, inst_ids = res
                if md5 in seen_md5:
                    continue
                seen_md5.add(md5)
                source_songs[tag] += 1
                for iid in inst_ids:
                    inst_counter[iid] += 1

                for seq in seqs:
                    arr = np.asarray(seq, dtype=np.uint16)
                    has_fim = tok.fim_middle_id in seq
                    if is_val:
                        f_val.write(arr.tobytes())
                        val_offsets.append((val_cursor, len(arr)))
                        val_lengths.append(len(arr))
                        val_cursor += len(arr)
                        if has_fim:
                            val_fim += 1
                    else:
                        f_train.write(arr.tobytes())
                        train_offsets.append((train_cursor, len(arr)))
                        train_lengths.append(len(arr))
                        train_cursor += len(arr)
                        if has_fim:
                            train_fim += 1

    np.save(out_dir / "train_offsets.npy", np.asarray(train_offsets, dtype=np.int64))
    np.save(out_dir / "val_offsets.npy", np.asarray(val_offsets, dtype=np.int64))

    def _len_summary(lens: List[int]) -> Dict[str, float]:
        if not lens:
            return {"count": 0}
        a = np.asarray(lens, dtype=np.int64)
        return {
            "count": int(len(a)),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "max": int(a.max()),
            "pct_le_1024": round(float((a <= 1024).mean()) * 100.0, 2),
        }

    stats = {
        "vocab_size": tok.vocab_size,
        "unique_songs_processed": len(seen_md5),
        "songs_by_source": dict(source_songs),
        "train_tokens": int(sum(train_lengths)),
        "val_tokens": int(sum(val_lengths)),
        "train_chunks": _len_summary(train_lengths),
        "val_chunks": _len_summary(val_lengths),
        "train_fim_chunks": train_fim,
        "val_fim_chunks": val_fim,
        "unique_instruments_observed": len(inst_counter),
        "top_instruments": {get_instrument_name(k): v for k, v in inst_counter.most_common(40)},
        "all_instrument_counts": {str(k): v for k, v in inst_counter.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Data] Saved train.bin ({stats['train_tokens']:,} tokens, {len(train_offsets):,} chunks) & val.bin ({stats['val_tokens']:,} tokens, {len(val_offsets):,} chunks)")
    print(f"[Data] Train chunks <=1024: {stats['train_chunks'].get('pct_le_1024')}% | Val chunks <=1024: {stats['val_chunks'].get('pct_le_1024')}%")
    print(f"[Data] Observed {len(inst_counter)} distinct instruments across {len(seen_md5):,} unique songs.")
    return stats
