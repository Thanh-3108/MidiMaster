# MIDI evaluation archive

Run artifacts are grouped by date and experiment. Source MIDIs and checkpoints remain in `D:\MidiMaster_Data\eval\holdout` and `D:\MidiMaster_Data\checkpoints`.

## 2026-12-12

- `2026-12-12/model_comparison/baseline/` — step10000 vs folk_bolero.
- `2026-12-12/model_comparison/soup_65_35/` — soup checkpoint.
- `2026-12-12/model_comparison/ranked_infill/` — ranked infill.
- `2026-12-12/local_harmony_conditioning/medium_folk_bolero/` — same-checkpoint A/B, bias 0 vs 1.25.

Each run separates `midi/reference`, `midi/generated`, and `reports`. Read its `README.md`; use `reports/listening_sheet.csv` for the paired files. The three original D: run folders remain unchanged as a backup because Windows denied write access there.
