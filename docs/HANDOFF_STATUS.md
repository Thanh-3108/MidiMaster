# Midi Master — Báo Cáo Hiện Trạng & Bàn Giao Công Việc (Handoff)

**Cập nhật:** 2026-12-10  
**Mục tiêu tổng thể:** Huấn luyện hoàn chỉnh model `MidiMasterModel medium` (~101.3M params, 140 nhạc cụ Đông–Tây, 7 Track Roles, FIM Infilling, Chord Conditioning, Pitch Bend / Sustain) và đóng gói thành **VST3 Plugin (JUCE C++ + Python FastAPI Sidecar)** ưu tiên chạy mượt trên **Cubase** để hướng tới thương mại hóa.

---

## 1. Tiến Độ Training Model (Đang chạy trên Kaggle)

- **Dữ liệu đã xử lý xong:** `D:\MidiMaster_Data\processed\`
  - `train.bin`: `453,690,596` tokens | `val.bin`: `13,875,199` tokens (`vocab_size = 852`, `seq_len = 2048`, doc-aligned offsets từ 177,088 bài MIDI thuộc `POP909-CL`, `Anthology-of-Chinese-Folk-Songs`, `MidiCaps`).
- **Checkpoint đã có sẵn trên máy:**
  - Baseline cũ: `best-20261210T094356Z-1-001/best/` (`step = 2000`, `val_loss = 0.9871`).
  - Checkpoint Kaggle mới nhất (đã xác minh): `D:\MidiMaster_Data\checkpoints\medium_step10000\best\` (`step = 10000`, `val_loss = 0.8139`).
- **Đối chiếu A/B (`step 2000` vs `step 10000` trên cùng seed=42):**
  - New Arrangement (`east_west_cinematic`, `PENTATONIC`, `Am7|Fmaj7|C|G|Am7|Em7`): `ab_step2000_new.mid` (9 tracks, 200 notes, `scale_adherence=1.0`, `passed_gate=True`) vs `ab_step10000_new.mid` (9 tracks, 197 notes, `scale_adherence=1.0`, `passed_gate=True`).
  - FIM Infilling (`Erhu COUNTER_ARP` trên `Untitled_score.mid`): `ab_step2000_fim.mid` (13 tracks, 1810 notes, `scale_adherence=0.9825`, `passed_gate=True`) vs `ab_step10000_fim.mid` (13 tracks, 1800 notes, `scale_adherence=0.9825`, `passed_gate=True`).
  - Cần nghe thử trực tiếp trong MuseScore/Cubase để đánh giá nhạc tính; `D:\MidiMaster_Data\folk_finetune\raw_curated\` đã có 344 file dân ca/ngũ cung sẵn sàng cho fine-tune nhẹ.

---

## 2. Hiện Trạng Codebase & Kiểm Thử Trên Máy

> Chuẩn vận hành agent và hiện trạng đã xác minh mới hơn: `docs/AGENT_STANDARD.md`. Triage full-suite: `docs/TEST_TRIAGE.md`.
> Tài liệu contract hiện hành và JSON Schema: `spec/midimaster_contract.json` và `spec/midimaster_contract.schema.json`. Trạng thái lỗi mới nhất: `docs/TEST_TRIAGE.md`.

- **Kiểm thử tự động đã pass:**
  - Core trước đây: `11 passed`.
  - Sau khi thêm baseline contract snapshot: `.\.venv\Scripts\python.exe -m pytest -q tests/test_contract_snapshot.py tests/test_midimaster.py tests/test_r1_upgrades.py` → **`12 passed in 26.82s`**.
- **Core Python (`midimaster/`):**
  - Đã hoàn thiện & kiểm thử: `instruments.py`, `tokenizer.py`, `model.py`, `data_pipeline.py`, `train.py` (đã thêm DDP), `generate.py`, `metrics.py`.
  - Các module mới được tạo trong đợt build VST (cần rà soát/kiểm thử tiếp): `chords.py`, `routing.py`.
  - Cập nhật: `instruments.py` đọc ontology từ `spec/midimaster_contract.json`; tokenizer khóa đối chiếu 852 token IDs. Quãng âm trong contract còn provisional; schema validation dùng `requirements-dev.txt`.
- **JUCE VST3 Plugin (`plugin/`):** Đã build VST3 và cài ở `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3`; host smoke test metadata/MIDI/audio process/state đã pass. UI Cubase thực tế và nhiều phần UI/engine mở rộng chưa nghiệm thu:
  - `plugin/CMakeLists.txt`
  - `plugin/Source/Plugin/PluginProcessor.h`, `PluginProcessor.cpp`
  - `plugin/Source/Plugin/PluginEditor.h`, `PluginEditor.cpp`
  - `plugin/tests/Vst3HostTest.cpp`, `plugin/third_party/tsf.h`
- **Bộ test E2E (`tests/e2e/`):** baseline cũ (2026-12-10) **209 passed, 91 failed**. Full suite trước tích hợp SF2 (2026-12-11): **301 passed, 1 failed trong 627.09s**. Sau khi tích hợp `TinySoundFont` + `plugin/assets/MidiMasterPreview.sf2`, Tier 1 đạt **42/42 passed trong 101.73s**, focused Tier 2 F21 **6/6 passed**, focused Tier 3 SF2 **1/1 passed** (full suite 302 tests chưa chạy lại sau sửa SF2).
- **Cập nhật 2026-12-11:** JSON Schema contract được thêm; contract snapshot **1 passed**. UI probe render editor thật và F17 geometry/render pass. Generation grammar giới hạn note duration cuối theo bars yêu cầu; ba focused Tier 4 regressions và toàn bộ Tier 4 đều pass. Host/UI/VST3 build pass sau khi thay JUCE-incompatible API trong offline-sidecar probe. 8 test chord-bias R1/R2 focused pass sau fix.
- **Tài liệu định hướng sản phẩm:** `docs/PRODUCT_VISION_AND_FEASIBILITY.md`.

---

## 3. Việc Cần Làm Tiếp (Khi Mở Phiên Mới / Sau Khi Kaggle Train Xong)

### Bước 1 — Nghiệm thu Checkpoint `step 10000`
1. Tải `best/` (và `latest/`) từ tab **Output** của Kaggle về thư mục local.
2. Chạy `scripts/generate_midi.py` + kiểm tra `evaluate_midi_quality` và nghe thử trên MuseScore / Cubase.
3. Test chế độ **FIM Infilling** trên file MIDI mẫu của user (ví dụ `Untitled_score.mid` trong artifact).

### Bước 2 — Hoàn Thiện & Đóng Gói VST3 (Ưu tiên Cubase)
1. Đã tích hợp SF2 audition engine/asset thật (`42/42` Tier 1 pass). Chạy lại full suite 302 tests để xác nhận mốc **302/302** sau thay đổi SF2.
2. Hoàn thiện **FastAPI Python Sidecar** dùng trực tiếp checkpoint `vocab_size = 852`, `generate.py`, `GrammarMasker`, hỗ trợ Lock/Infill theo Track Role & Bar-level Regen.
## 4. Đổi hướng chiến lược (2026-12-12) — "AI Hỗ Trợ Infill" Đo Được, Nghe Được

- **Đánh giá trung thực:** Pipeline kỹ thuật đã chạy thông (`step 10000`, `val_loss = 0.8139`, E2E tests pass), nhưng **chất lượng âm nhạc chưa đạt** (bè điền an toàn, lặp nốt, nhiều lúc rối). Chỉ số `passed_gate=True` chỉ đo hợp lệ cấu trúc, không đo độ hay.
- **6 quyết định đã chốt:**
  1. **Kịch bản chính:** Infill thật sự (bôi đen ô nhịp/chọn nhạc cụ cần điền trên bài có sẵn).
  2. **Môi trường:** App Standalone rời (xuất/nhập `.mid` với MuseScore/Cubase); VST3 để sau khi AI đạt chất lượng.
  3. **Cách đánh giá:** Bài thi giấu bài trên tập holdout (`D:\MidiMaster_Data\eval\holdout\`, 7 bài) + nghe A/B với bản gốc.
  4. **Bộ não AI:** Đã chốt giữ lõi tự train (`vocab_size = 852`) và tối ưu sampling + reranking ở Giai đoạn 3.
  5. **Luồng thao tác mục tiêu:** Chọn vùng → tick nhạc cụ → Generate → 3–4 phiên bản → Play → Accept → Export `.mid` (bỏ khái niệm `LOCK`/`INFILL`/`MUTE` rườm rà).
  6. **Dữ liệu & bản quyền:** Dùng cá nhân/nghiên cứu trước; provenance đã ghi trong `docs/DATA_PROVENANCE.md` & `spec/data_manifest.json`.

### Tiến độ đã hoàn tất (Giai đoạn 0 → Giai đoạn 3)
- **Giai đoạn 0 (Đóng băng & Provenance):** Tạo `docs/DATA_PROVENANCE.md` và `spec/data_manifest.json`.
- **Giai đoạn 1 (Bài thi giấu bài):** Tạo `scripts/eval_infill.py`, `tests/test_eval_infill.py` (`3 passed`), và `D:\MidiMaster_Data\eval\holdout\` (7 bài).
- **Giai đoạn 2 & 3 (Đo & Cải tiến chất lượng):**
  - Baseline `step10000` (28 lượt): `avg_pitch_class_overlap=0.8607`, `avg_onset_f1_16th=0.4183`, `avg_ngram_rep3=0.1638`.
  - Baseline `folk_bolero` (28 lượt): `avg_pitch_class_overlap=0.8583`, `avg_onset_f1_16th=0.4240`, `avg_ngram_rep3=0.1187`.
  - Thử nghiệm `soup_65_35` (`0.65*step10000 + 0.35*folk_bolero`, 14 lượt): `0.8221` / `0.4085` / `0.2309` → **đã loại** vì kém hơn.
  - Thêm `score_infill_candidate()` và `generate_ranked_infill_variants()` (chọn lọc từ 3 mẫu `[0.92, 1.02, 1.10]` + `polish_score_for_notation`) vào `midimaster/generate.py`.
  - **`folk_bolero_rerank` (14 lượt):** `avg_pitch_class_overlap=0.9066`, `avg_onset_f1_16th=0.4598`, `avg_ngram_rep3=0.0287` (giảm ~4x lặp), `avg_unique_pitch_classes=7.07`.
  - Unit tests `tests/test_midimaster.py`, `tests/test_r1_upgrades.py`, `tests/test_eval_infill.py`: **15 passed in 18.42s**.
  - Lưu ý kiểm thử VST3/SF2 trước đó: Tier 1 đạt `42/42` sau khi tích hợp `TinySoundFont` + `plugin/assets/MidiMasterPreview.sf2` + `Live MIDI Capture`; full suite 302 tests chưa chạy lại sau thay đổi SF2/Live Capture/rerank.

### Xác minh Giai đoạn 4 (2026-12-12)
- Sidecar `mode=infill` trả mặc định 3 ranked variants; vẫn giữ tương thích `fim_infill` single-result khi không opt-in.
- In-memory ranked infill giữ nguyên context ngoài span và dựng score/MIDI từ cùng slots; regression `tests/test_ranked_infill_context.py` pass.
- Standalone đã có luồng Open MIDI → kéo chọn bars → tick instrument → Generate → audition variants → Accept → Export; preview chưa Accept không được dùng làm export snapshot.
- UI transport: Play/Pause dùng một nút gọn, Stop đưa preview về đầu; thanh scrub dưới dock hỗ trợ click/kéo để tua. Kéo ruler vẫn chọn range bars để infill.
- Số ranked variants chọn được từ 1–6 ngay cạnh Generate (mặc định 3), đồng bộ giới hạn Sidecar; UI hiển thị tối đa 6 nút audition.
- Đã bundle GeneralUser GS GM SoundFont và license; processor swap SoundFont qua pending/retired ownership để không free active synth trên audio callback. Chưa có TSan/stress proof cho mọi allocation trên processBlock.
- Full suite: **308 passed in 673.37s**. Release build VST3/Standalone/UIProbe thành công; VST3 được cài và chứa `GeneralUser-GS.sf2` cùng license.

### Trạng thái chuyển tiếp sau Giai đoạn 4
- Giai đoạn 4 đã đạt quality gate: sidecar ranked infill, Standalone workflow, GM SoundFont, build Release và full suite đều đã được xác minh ở trên.
- Các benchmark/checkpoint và dữ liệu training giữ nguyên; không ghi đè checkpoint cũ. Mọi dữ liệu có provenance `unknown`/`false` vẫn chịu quy tắc trong `docs/DATA_PROVENANCE.md` trước khi thương mại hóa.
- Giai đoạn 5/VST3 native tiếp theo chỉ bắt đầu sau nghiệm thu nghe thực tế trong MuseScore/Cubase; giới hạn TSan/audio callback đã được ghi nhận, không coi là đã chứng minh chỉ từ full suite.

### Xác minh môi trường và launcher (2026-12-12, phiên opencode)
- **`.venv`:** Python 3.11.9, torch 2.15.0+cpu; `ssl`/`ctypes` import OK và sidecar load checkpoint `medium_folk_bolero` với `/health` trả `model_loaded=true`, `vocab_size=852` (cổng 8766). Lỗi `_ssl`/`_ctypes` DLL được báo trước đó **không tái hiện** trong phiên này.
- **`D:\MidiMaster_Env`:** sidecar runtime OK (health sau ~2s, checkpoint `medium_folk_bolero`). Môi trường này **thiếu** `jsonschema`, `websockets`, `python-multipart`; vì vậy dùng `D:\MidiMaster_Env` cho Standalone runtime và `.venv` cho full test suite. Cả hai môi trường không cài `soundfile` (code hiện không dùng).
- **Artifact đã kiểm tra:** `MidiMaster.exe` (12/12 10:11, 4.66 MB), `Vst3HostTest.exe` (12/12 10:10), `MidiMasterUIProbe.exe` (12/12 10:11), VST3 cài đặt chứa `GeneralUser-GS.sf2` (30.82 MB) + license; 7 file holdout đủ.
- **Sửa launcher:** `Launch_MidiMaster_Standalone.bat` trước đây chờ sidecar bằng một biểu thức Python chỉ thử một lần rồi `timeout 2s`, dễ mở app khi sidecar chưa sẵn sàng (editor chỉ health-check một lần). Đã thêm `scripts/wait_for_sidecar.py` poll `/health` có timeout 60s và dùng trong bat; thêm `tests/test_wait_for_sidecar.py`.
- **Kiểm chứng:** `pytest -q tests/test_wait_for_sidecar.py` → **2 passed**; `tests/test_ranked_infill_context.py tests/test_eval_infill.py tests/test_contract_snapshot.py` → **5 passed in 4.20s**. Full suite chưa chạy lại sau thay đổi launcher (thay đổi không chạm plugin/sidecar runtime).
- **Chưa xác minh:** phản hồi nghe thực tế từ Standalone/MuseScore/Cubase; đồng bộ contract JSON sang C++ vẫn là việc của Giai đoạn 5.

### Chọn thiết bị suy luận & tối ưu AMD/iGPU (2026-12-12, phiên opencode)
- **Backend:** sidecar nhận `MIDIMASTER_DEVICE=auto|cpu|cuda|dml` (alias `gpu`→`cuda`, `directml`→`dml`). `auto` = CUDA nếu có, ngược lại CPU; `dml` chỉ dùng khi chọn tay vì đo thực tế chậm hơn CPU. Yêu cầu GPU không khả dụng trả lỗi 422 rõ ràng; riêng biến môi trường lúc khởi động sẽ fallback kèm cảnh báo.
- **API:** `/devices` trả catalog `auto/cpu/cuda/dml` + `available`/`detail`/`active_name`; `/health` thêm `device_backend` và `device_name` (ví dụ `AMD Radeon 780M Graphics`). `/models/load` nhận `device` và trả metadata sau khi swap model.
- **DirectML:** đã tạo môi trường riêng `D:\MidiMaster_Env_DML` (Python 3.11.9, torch 2.4.1+cpu, torch-directml 0.2.5.dev240914, numpy 1.26.4 + đủ dependency sidecar), tái lập bằng `requirements-sidecar-dml.txt`. Launcher tự dùng môi trường này khi `MIDIMASTER_DEVICE=dml`.
- **Đo trên Radeon 780M (medium_folk_bolero, 96 token):** DirectML load model ~2.5s, **8.8 tok/s**; CPU (torch 2.15, 8 thread mặc định) **16–20 tok/s**. Thử 4/6/8/10/12/16 thread: 19.9–20.8 tok/s (rất phẳng), nên giữ mặc định 8 thread. `torch.set_float32_matmul_precision("high"/"medium")` không nhanh hơn fp32 (19.3/17.4 tok/s) nên không bật bf16 ngầm. Kết luận: `auto` không tự chọn DML trên iGPU; người dùng có thể chọn “GPU (DirectML)” trong UI khi muốn giải phóng CPU cho DAW.
- **UI C++:** combo Auto/CPU/GPU (CUDA)/GPU (DirectML) ở header, item bị disable theo `/devices`; khi đổi thiết bị sẽ gọi `/models/load` bất đồng bộ, khóa combo trong lúc reload và hiển thị tên thiết bị thật ở status. VST3 mới đã build và cài đè vào `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3`.
- **Build note:** trên máy này MSVC không có `vcvars*.bat`; phải set tay `INCLUDE`/`LIB`/`PATH` trỏ `D:\VSBuildTools\MSVC\VC\Tools\MSVC\14.44.35207` và Windows SDK `10.0.26100.0`, đồng thời thêm `Microsoft.VC143.DebugCRT` vào `PATH` để `vst3_helper.exe` (build Debug) chạy được.
- **Test:** `tests/test_sidecar_device.py` → **7 passed**; `tests/test_wait_for_sidecar.py` → **2 passed**; smoke DirectML end-to-end qua HTTP (health → load dml → generate → load cpu → generate) pass.

### Local harmony leakage fix & inference A/B (2026-12-12)
- `estimate_chord_at_tick()` previously mishandled exclusions: it subtracted unmasked tails instead of the masked overlap, and still kept original note intervals for partially masked notes. It could therefore use target-span notes as chord evidence during FIM.
- Fixed exclusion by splitting each note/window overlap into visible segments around the excluded interval. Added regressions for full-window and partial-window masks in `tests/test_r1_upgrades.py`.
- Focused suite: `tests/test_contract_snapshot.py tests/test_r1_upgrades.py tests/test_midimaster.py tests/test_ranked_infill_context.py tests/test_eval_infill.py` → **24 passed in 20.49s**.
- Same-checkpoint inference A/B on 7 holdout MIDIs (`medium_folk_bolero/best`), same per-pair seed and 4-bar context, target bars 2–3: chord bias 0.0 vs default 1.25/local-harmony conditioning. Four pairs changed and three were identical. Mean B−A: pitch-class overlap **−0.0257**, onset F1 **+0.0222**, density ratio **+0.0075**; this is a mixed trade-off, not a consistent quality win.
- A/B MIDI pairs and metrics: `eval_runs/2026-12-12/local_harmony_conditioning/medium_folk_bolero/` (`reports/SUMMARY.md`, `reports/listening_sheet.csv`, `reports/ab_metrics.json`, 14 MIDI files). No human listening A/B has been completed. **Do not retrain yet** based on this evidence; audition pairs first and use a broader multi-seed holdout before deciding. The A/B compares inference-time steering only; it does not compare trained checkpoints or demonstrate learned theory.
- Organized archive: `eval_runs/README.md` indexes all four experiments; each run separates reference/masked/generated MIDI and reports. The original three D: run folders were left intact because Windows denied write access; the archive contains verified copies with report paths rewritten and checksummed against those originals.
- User listening feedback: Căn Nhà Màu Tím A/B crops were too short; Chuyến Tàu Hoàng Hôn A/B had poor harmony and illogical melodic progression; POP909 melodies were generally good with occasional clashes; Untitled sounded unchanged in the full arrangement. The initial A/B used four-bar crops, so full-length A/B files and solo infill-only clips were added under `midi/full_arrangement/` and `midi/infill_only/`. For Untitled, Guzheng bars 2–3 changed from 13 source notes to 5 generated notes, but A/B are identical and seven other tracks remain preserved.

## Confidence gated harmony and manual progression (2026-12-12)

- Automatic chord conditioning for FIM now uses a confidence gate (`0.35`) and excludes the active target slot from per-bar chord evidence. When the remaining locked tracks do not support a stable chord, the prompt receives `CHORD_NONE`; local chord bias already abstains when local evidence is absent.
- Sidecar `/generate` accepts the existing `chords` array as an explicit per-bar progression and now reports whether conditioning came from `manual_progression` or `confidence_gated_context`. Standalone adds an optional chord text field beside the instrument controls; enter one symbol per selected bar (for example `C#m F#m`). Leaving it blank uses automatic inference.
- Focused verification: `tests/test_r1_upgrades.py tests/test_ranked_infill_context.py tests/test_contract_snapshot.py tests/test_sidecar_device.py` → **23 passed in 13.90s**. Release `MidiMasterUIProbe` and `MidiMasterVST3_VST3` builds passed; the VST3 was installed and the editor rendered through the UI probe. Targeted Sidecar FIM/ranked-infill E2E: **2 passed, 36 deselected**.
- Same checkpoint, same seed, same masked 4-bar context for Chuyến Tàu Hoàng Hôn: automatic context used `NONE | NONE` and generated 11 notes; manual `C#m | F#m` generated 8. Both exports are 168 bars, preserve all non-target tracks and target notes outside bars 2–3. Objective pitch overlap/onset F1: automatic `0.5332 / 0.2143`; manual `0.4837 / 0.1600`. Metrics do not prove subjective improvement; listen before selecting a version.
- A/B files: `eval_runs/2026-12-12/local_harmony_conditioning/medium_folk_bolero/midi/confidence_vs_manual/`; report and listening sheet: `reports/confidence_vs_manual.json` and `reports/confidence_vs_manual_listening_sheet.csv`.
- Checkpoint was not retrained. The manual progression used for this diagnostic is an explicit test condition, not a claim that the chord chart is a definitive transcription.
