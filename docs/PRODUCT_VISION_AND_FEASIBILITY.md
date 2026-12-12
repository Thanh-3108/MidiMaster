# Midi Master — Product Vision, VST3/AU Plan & Technical Feasibility Notes

> **Status:** Reference roadmap & context preservation document (saved per user request on 2026-12-10).  
> **Primary immediate priority:** Model training & fine-tuning quality on GPU (Colab / Cloud) before VST implementation.

---

## 1. Product Positioning & Core Concept
- **Positioning:** *AI Co-Arranger & East-West Ensemble Assistant* (VST3 / AU Plugin inside DAWs such as FL Studio, Ableton, Cubase, Logic Pro).
- **Core USP:** Combines Western orchestral/modern ensemble (`Piano`, `Violin 1 & 2`, `Viola`, `Violoncello`, `Classical Guitar`, `Bass Guitar`, `Flute`, `New Age Synth Counter/Arp`, `Drum Kit`) with expressive East Asian instruments (`Erhu`, `Guzheng`, `Pipa`, `Dizi`, `Xiao`, `Yangqin`, `Zhonghu`, `Guqin`, `Suona`), **7 Track Roles**, native **Pitch Bend / Sustain Pedal**, and **Multi-Track / Bar-Level Infilling (FIM)** offline/locally inside the DAW.
- **Target Workflow:** Producer drags existing MIDI (e.g., Piano chords or lead melody) from DAW into the plugin → selects missing Track Roles / Instruments → optionally specifies Chord Track or bar span (e.g., bars 5–8) → AI generates/infills aligned tracks → Producer auditions via lightweight `.sf2` SoundFont preview and drags multi-channel `.mid` (up to 16 MIDI channels) back into DAW / Kontakt (Silk, Jade Ethnic Orchestra, Spitfire, etc.).

---

## 2. Planned UI/UX Architecture (1120 × 720 px Modern Studio Dark)
- **Color Coding:**
  - `#2DD4BF` (Teal): `LOCK` (user-supplied context MIDI)
  - `#F59E0B` (Amber): `INFILL` (AI-generated / masked target region)
  - `#A78BFA` (Light Purple): Pitch Bend & Sustain Pedal expression overlays
- **4-Zone Layout:**
  1. **Top Header Bar (56 px):** Ensemble Presets (`Image Ensemble 13-Track`, `East-West Cinematic`, `Chinese Folk Quintet`, `Modern C-Pop Ballad`), Drag-and-Drop MIDI import, Mode Switcher (`New Arrangement` vs `FIM Infill`), Bars (`4/8/16/32`), `DAW Sync` (BPM/TimeSig), built-in `.sf2` Audition Play/Stop, Inference Engine & hardware status (`CUDA / CPU / Local Sidecar`).
  2. **Chord & Mask Ruler (68 px):** Interactive bar ruler for bar-level span selection (e.g., bars 5–8) + `Chord Conditioning Lane` (manual chord symbol entry like `Am7 | Fmaj7 | C | G/B` or `Auto-Detect Chords` from locked MIDI).
  3. **7-Role Arrangement Matrix & Piano Roll (508 px):**
     - Left header (`290 px`): 7 Track Roles (`MELODY_LEAD`, `COUNTER_ARP`, `HARMONY_PAD`, `ACCOMPANIMENT`, `ENSEMBLE_INNER`, `BASS`, `DRUMS`) with `+` sub-track expansion, 140-instrument filterable selector, 3-state toggle (`LOCK / INFILL / MUTE`), MIDI Channel routing (`Ch 1–16`), and per-track `Regen`.
     - Right canvas: Multi-track Piano Roll with teal/amber note coloring, purple Pitch Bend curves, Sustain Pedal lane, and dashed FIM mask regions.
  4. **Bottom Expression, Sampling & Export Dock (88 px):** `Creativity` (Temperature/Top-p), `Note Density` (Grammar/logit bias), `Expression Depth` (Velocity/Pitch Bend/Sustain scaling), `GENERATE / INFILL` progress button (`tokens/sec`), and `Drag Full Arrangement` / `Drag Active Track` `.mid` export back to DAW.

---

## 3. Technical Feasibility Check (Comparing Plan vs. Current Codebase)

### A. Which Model Path Fits This VST Vision?
- **Custom `MidiMasterModel` (Option B — `small` 24M / `medium` 101.3M / `large` 266.7M)** aligns **directly** with this VST architecture:
  - Already implements the **140 instruments**, **7 Track Roles**, **Chord tokens**, **Pitch Bend / Pedal tokens**, **Track-FIM**, and **Llama-style RoPE + SwiGLU + GQA + KV-Cache** (which maps cleanly to `llama.cpp` / GGUF or ONNX Runtime C++ export).
- **SkyTNT `tv2o-medium` Dual-LoRA (Option A)** currently produces stronger out-of-the-box musical phrasing (`val_loss = 0.4606`), **but** uses `MIDITokenizerV2` (strictly time-ordered events, 16 GM channels, no `ROLE_*` tokens, no `CHORD_*` conditioning, no Track-FIM or Bar-level Infilling).
  - **Takeaway:** Option A is great as an immediate quality benchmark / scratch-continuation engine or synthetic data/teacher source, while **Option B trained deeply on Cloud GPU (Colab/L4/A100)** is the required backbone for the full Smart Infilling VST.

### B. Gaps / Corrections Needed Between Current Code & VST Plan
1. **Bar-Level Infilling (e.g., bars 5–8 of Guzheng) — NOT YET IMPLEMENTED:**
   - Current `tokenizer.py` (`encode_score_chunks`) only implements **Track-level FIM** (masking one entire track across all bars of the chunk).
   - **Required upgrade before/during next Option B training:** Add **Bar-Span FIM** (masking a specific `(track_idx, bar_start..bar_end)` span while keeping surrounding bars of that same track in `<FIM_PREFIX>`) so the model learns smooth transitions across bar boundaries (`bar 4 -> [5..8] -> bar 9`).
2. **User-Driven Chord Conditioning (`Am7 | Fmaj7 | C | G/B`) — PARTIALLY IMPLEMENTED:**
   - Current `tokenizer.py` detects 72 basic chords (`maj`, `min`, `7`, `maj7`, `min7`, `sus`) + `NONE` per bar using unweighted pitch-class counts, and `generate.py` lets the model sample `CHORD_*` freely rather than accepting user-specified chords.
   - **Required upgrade:** Expand chord vocabulary if needed (e.g., `dim`, `aug`, `m7b5`, `sus2`, `add9`) or map slash chords (`G/B` -> `G_maj` + bass hint), and add a `chord_progression` parameter in `generate_from_spec` / `infill_track_on_midi` that **forces** the exact `CHORD_*` token right after each `BAR` token during decoding + optionally biases note logits toward chord tones!
3. **Pitch Bend Expression Sparsity in Training Data — HIGH ATTENTION NEEDED:**
   - Current `POP909` and `chinese_folk` datasets contain little to no `PitchBend` events, and `MidiCaps` varies widely (`0` pitch bends observed in our early sample generations).
   - **Required upgrade:** Before claiming realistic Erhu/Dizi/Guzheng phrasing, audit/filter `MidiCaps` (or add expressive solo/East-Asian MIDI with real pitch bends/vibrato) so `BEND_*` tokens appear frequently in training chunks for bowed/plucked solo instruments.
4. **16-Channel Routing vs. `decode_tokens_to_score`:**
   - Current `decode_tokens_to_score` caps non-drum tracks at `<= 15` (keyed by `inst_id`). This fits 16-channel DAW/Kontakt routing cleanly, though if the VST supports multiple sub-tracks with the same `inst_id` (e.g., two Piano tracks), channel assignment must be explicit per VST slot (`1..16`, `Ch 10` for drums).
5. **VST Backend Deployment Path (Feasibility Confirmed):**
   - **Stage 1 (MVP):** JUCE C++ frontend communicating over localhost HTTP/WebSocket with a FastAPI Python sidecar running `generate.py` (`MidiMasterModel` + `GrammarMasker`). Fast to prototype (days).
   - **Stage 2 (Production):** Because `MidiMasterModel` is a clean `RoPE + SwiGLU + GQA + KV-Cache` Decoder-Only Transformer with an 852-token vocabulary, exporting weights to **GGUF (`llama.cpp` / GGML)** or **ONNX Runtime (C++ API)** + porting the deterministic `MidiMasterTokenizer` & `GrammarMasker` (~400 lines) to C++ is very practical and avoids bundling Python/PyTorch in `.vst3`.
   - **Real-time Audio/MIDI Thread Safety:** Always run inference on a dedicated worker thread in JUCE and transfer finished MIDI events to `processBlock` via a lock-free ring buffer/FIFO; preview via lightweight SoundFont (`TinySoundFont` C/C++ single-header or `FluidSynth`).

---

## 4. Immediate Priority Order
1. **Now:** Train & validate strong generative models on GPU (`MidiMaster_Cloud_Train.ipynb` — Option A for fast high-musicality validation; Option B `medium 101.3M` for full `7 Roles + FIM + Chords` capability).
2. **Next (Pre-VST Model Upgrade):** Add **Bar-Span FIM**, **Forced Chord Track API**, and **Pitch-Bend-enriched data** into Option B before final long GPU pretraining.
3. **Then (VST Prototype):** Build JUCE + FastAPI Local Sidecar MVP to test real DAW workflow inside FL Studio / Ableton / Cubase before porting inference to C++ (ONNX / GGML).
