# Local harmony conditioning A/B

Use `reports/listening_sheet.csv` to compare A (bias 0) and B (bias 1.25).

- `midi/crop_4bars/`: original short test crops, retained for provenance.
- `midi/full_arrangement/`: complete source-length arrangements with only the selected target span replaced; all other bars/tracks preserved.
- `midi/infill_only/`: solo playback of the generated two-bar target span.
- `reports/`: metrics, listener notes and listening sheet.

## Confidence gate A/B: Chuyến Tàu Hoàng Hôn

The newer diagnostic compares automatic chord conditioning with a manual two-bar chord progression using the same checkpoint, seed, masked four-bar context, target track, and target span. Automatic inference excludes the target track from full-bar harmony evidence and requires confidence `>= 0.35`; with only weak remaining context, it conditions on `NONE | NONE`. Manual input `C#m | F#m` conditions on those explicit chords.

Both are full-length 168-bar arrangements with only bars 2–3 of Acoustic Guitar replaced. Solo infill clips are also included. Every other track and every target note outside the selected span was verified unchanged.

| Variant | Chords | Notes | Pitch overlap | Onset F1 |
| --- | --- | ---: | ---: | ---: |
| A: confidence gated | NONE / NONE | 11 | 0.5332 | 0.2143 |
| B: manual progression | C#m / F#m | 8 | 0.4837 | 0.1600 |

Metrics are comparisons to the original target notes, not a measure of perceived musicality. The manual progression is an experimental condition and still needs listening review.

- Listening sheet: `reports/confidence_vs_manual_listening_sheet.csv`
- Machine-readable run: `reports/confidence_vs_manual.json`

For easier location, `midi/confidence_vs_manual/listen_bars01-04_infill02-03/` contains four-bar excerpts (bars 1–4) with MIDI marker events at the start and end of the Acoustic Guitar infill (bars 2–3).
