# T3 Code handoff — MidiMaster

**Workspace:** `C:\Users\LENOVO\Downloads\Midi Master`
**Prepared:** 2026-12-12 (Asia/Saigon)
**Purpose:** Continue work from the previous Codex session in T3 Code. T3 Code is an agent control surface; the repository and model do not need format conversion.

## Read first

1. `AGENTS.md`
2. `docs/AGENT_STANDARD.md`
3. `docs/HANDOFF_STATUS.md`
4. `docs/PRODUCT_VISION_AND_FEASIBILITY.md`
5. `docs/TEST_TRIAGE.md`

## Current project state

MidiMaster is a JUCE VST3 + FastAPI Sidecar music-generation project. Local checkpoint used for recent MIDI work: `D:\MidiMaster_Data\checkpoints\medium_folk_bolero\best`.

Recent changes in the Codex session:

- FIM automatic per-bar chord conditioning now gates by confidence and excludes the target slot from full-bar chord evidence. If the remaining locked context is not sufficiently supported, the conditioning chord is `CHORD_NONE`.
- Sidecar generation returns whether chord conditioning came from an explicit progression or confidence-gated context.
- Standalone has an optional chord progression field: one chord per selected bar, for example `C#m F#m`; blank means infer from locked tracks.
- Chuyến Tàu Hoàng Hôn A/B rerun is under `eval_runs/2026-12-12/local_harmony_conditioning/medium_folk_bolero/`. The newly generated short excerpts are in `midi/confidence_vs_manual/listen_bars01-04_infill02-03/`; the infill is on Acoustic Guitar, bars 2–3 (one-based). Full arrangements and isolated infill files are also present.
- This A/B is not evidence to retrain yet. Automatic abstention generated 11 notes; the experimental `C#m | F#m` progression generated 8. Objective pitch/onset scores were lower for the manual variant. The chord chart is not a verified transcription; human listening review is still needed.
- Do not train or overwrite checkpoints. Wait for listening feedback, then decide whether to adjust the chord chart/conditioning or evaluate across more songs/seeds.

## Verification already completed

- Focused Python suite: **23 passed** (`tests/test_r1_upgrades.py`, `tests/test_ranked_infill_context.py`, `tests/test_contract_snapshot.py`, `tests/test_sidecar_device.py`).
- Targeted Sidecar FIM/ranked variants E2E: **2 passed, 36 deselected**.
- Release `MidiMasterUIProbe` and `MidiMasterVST3_VST3` built; VST3 installed to `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3`; editor rendered through the UI probe.
- Full repository test suite was not run in this pass.

## Git/worktree warning

Current checkout is on branch `main`, has no configured Git remote, and contains many pre-existing staged additions plus unstaged/untracked changes. Inspect `git status --short` before any Git operation. Do not reset/clean or start an isolated worktree; the current uncommitted work is the only local copy of several project artifacts.

## Suggested first T3 Code prompt

> Continue the MidiMaster project from `AGENTS.md` and `docs/T3_CODE_HANDOFF.md`. First inspect `git status --short` and the current A/B report; preserve every existing staged/unstaged/untracked file. Do not run training or alter checkpoints. The immediate pending item is human listening review of Chuyến Tàu Hoàng Hôn, bars 2–3 on Acoustic Guitar, comparing the short A/B excerpts; after that, use the listening feedback to choose the next implementation task. Do not use a worktree or Git cleanup while this checkout is dirty.
