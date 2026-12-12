# Local-harmony inference A/B

- Checkpoint: `D:\MidiMaster_Data\checkpoints\medium_folk_bolero\best`
- Same seed per pair; same 4-bar context; target bars 2–3; CPU. A: chord bias 0.0. B: default chord bias 1.25 with local harmony conditioning.
- Pairs: 7; identical outputs: 3; changed outputs: 4.
- Mean B−A metric deltas: `{"context_pitch_class_overlap": 0.027557142857142867, "density_ratio": 0.007514285714285711, "ngram_rep3": 0.0047714285714285706, "ngram_rep4": 0.004928571428571429, "onset_f1_16th": 0.022157142857142854, "pitch_class_overlap": -0.025728571428571434, "unique_pitch_classes": -0.42857142857142855}`
- Metrics are objective proxies only. They do not establish perceived musical quality. The MIDI pairs are full arrangements; A/B exports are listed in `listening_sheet.csv`.

## Listener feedback and corrected playback files

- Căn Nhà Màu Tím: prior A/B files were 4-bar crops from a 185-bar source. Full-arrangement A/B files now preserve the rest of the song, and isolated infill clips are available.
- Chuyến Tàu Hoàng Hôn: listener reports both outputs have incorrect harmony and illogical melody progression.
- POP909: listener reports the melodies are generally good, with a few clashes.
- Untitled: listener perceived no change. The selected Guzheng span changed technically (13 source notes replaced with 5), while seven other tracks were preserved; A and B are identical.

Use `listening_sheet.csv` to choose full arrangement or isolated two-bar infill.

### Chuyến Tàu Hoàng Hôn: context diagnostic

The 4-bar crop contains only Acoustic Guitar, Bass and Drums. After masking the guitar target, the preserved context is too sparse: bar-level detection labels both target bars C#sus, while all eight local-harmony windows return NONE. The model generated 12 notes but had no reliable local chord sequence to follow. Recommended next: make chord conditioning confidence-aware and let the user provide an explicit chord progression; then rerun the A/B. Do not train from this failure yet.
