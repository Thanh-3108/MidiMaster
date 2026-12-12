# Test triage — baseline 2026-12-10

## Kết quả chạy

Lệnh: `.\.venv\Scripts\python.exe -m pytest -q tests --tb=short` (được cấp quyền để suite bind localhost và chạy Sidecar).  
Kết quả: **209 passed, 91 failed** trong 416.93s.  
Phân bố lỗi theo file: `test_r3_tier1.py` 34, `test_r3_tier2.py` 38, `test_tier3_cross_feature.py` 14, `test_tier4_scenarios.py` 5.

Lần chạy sandbox mặc định trước đó không phải baseline đáng tin cậy cho endpoint E2E: Windows trả `WinError 10013` khi mở socket localhost. Suite phải chạy trong môi trường cho phép loopback.

Sau baseline, host CLI no-args đã được sửa và test riêng pass; contract parity/core cùng R1/R2 E2E gần nhất pass (**12** và **167** test tương ứng). Chưa chạy lại full suite sau các sửa đổi này; không suy diễn số fail mới từ baseline.

## Phân loại sơ bộ

Phân loại này dựa trên test name, output full-suite và probe host hiện tại; cần cập nhật mỗi test sau khi xem traceback riêng. Không có test nào được đề nghị xóa ở bước này.

| Rổ | Số lượng | Nhận định hiện tại | Hành động |
|---|---:|---|---|
| A — Chưa triển khai/chưa đạt hành vi sản phẩm | 90 | Phần lớn là R3 UI zones/role matrix, routing trong plugin, transport/audio, state mở rộng và workflow cross-feature/tier4. Probe hiện chỉ trả metadata host, chưa cung cấp dữ liệu UI mà test yêu cầu; nhiều khả năng feature chưa triển khai đầy đủ. | Chia theo feature, đối chiếu product vision, triển khai tuần tự; không sửa assertion để né thiếu chức năng. |
| B — Harness/định nghĩa cần kiểm tra | 1 (đã sửa, chờ full rerun) | `test_f16_t2_host_probe_no_args_returns_usage_nonzero`: host tự lấy bundle cài đặt khi chạy không đối số, trái contract Usage/exit 2 mà test yêu cầu. | Đã bỏ fallback ngầm ở `Vst3HostTest.cpp`; test riêng pass. Full-suite chưa chạy lại sau sửa. |
| C — Test trùng/lỗi thời đã chứng minh | 0 | Chưa có bằng chứng test nào thừa hoặc obsolete. | Không xóa test. |

**Ghi chú:** Rổ A là phân loại sơ bộ theo mục tiêu sản phẩm, không khẳng định mọi test trong rổ đã có root cause hoàn chỉnh. Một số test có thể chuyển sang B sau khi xem traceback cụ thể. Không coi toàn bộ 91 lỗi là “spec drift”.

## Cập nhật rà soát ngày 2026-12-11

- Contract: thêm `spec/midimaster_contract.schema.json`, validate Draft 2020-12 trong `tests/test_contract_snapshot.py`, và thêm `requirements-dev.txt`. Test contract snapshot chạy lại: **1 passed**.
- UI probe: `VST3ProbeEnv.inspect_ui()` gọi binary `MidiMasterUIProbe.exe` với `--vst3`, `--case ui` và tùy chọn `--output-png`. `plugin/tests/EditorUiProbe.cpp` khởi tạo processor/editor thật, render qua `SoftwareImageType`, kiểm tra frame không trống rồi ghi PNG; geometry/colors lấy từ API editor. `Vst3HostTest.cpp --case ui` từ chối rõ ràng vì VST3PluginWindow không hỗ trợ render offscreen hợp lệ.
- **Đã xác minh:** `test_f17_zone1_geometry_and_studio_dark_render` pass riêng (**1 passed in 2.70s**); output trực tiếp `D:\MidiMaster_Build\f17-probe.png` là PNG 1120×720, 90,589 bytes, probe trả exit 0. Sau khi bổ sung các case host thật và SPSC MIDI queue, Tier 1 (`tests/e2e/test_r3_tier1.py`) chạy xong: **41 passed, 1 failed** trong 102.18s.
- Các test F17–F20 Tier 1, DAW PlayHead, fallback synth, SPSC worker→audio transfer, bounded block timing và các state/APVTS round-trip đều pass ở lần chạy này. Còn lại `test_f21_sf2_audition_load_and_render`: fail vì plugin chưa tích hợp SF2 loader/asset; report ghi `sf2_engine_ready=false`, không khẳng định giả.
- **Đã xác minh:** `tests/e2e/test_r3_tier2.py` pass **43/43 trong 148.92s**. Các kiểm tra bao gồm sample-rate/block matrix, idle silence, null PlayHead, SPSC stress/panic, fallback khi SF2 thiếu/hỏng, state corrupt/max-slots/overwrite, và các biên UI/import/routing.
- **Đã xác minh:** `tests/e2e/test_tier3_cross_feature.py` sau các sửa Sidecar, host-probe và UI contract đạt **25 passed trong 133.98s**. Build mới nhất đã compile `Vst3HostTest`, `MidiMasterUIProbe` và `MidiMasterVST3_VST3`. Gap SF2 thật vẫn còn: không có SF2 asset/engine; fallback synth tiếp tục được báo rõ thay vì giả SF2 playback.
- **Đã xác minh:** Ba test Tier 4 từng fail đều pass focused: East-West 13-track, preset + Untitled import, và offline Sidecar (**3/3**). East-West root cause là `DUR_*` ở bar cuối có thể đẩy note-off ra ngoài độ dài yêu cầu; `GrammarMasker` giờ giới hạn duration token theo ticks còn lại.
- **Đã xác minh:** Toàn bộ `tests/e2e/test_tier4_scenarios.py` pass **12/12 trong 178.04s**. Build lại host, UI probe và VST3 sau sửa JUCE offline check cũng pass. `test_scratch_generation_duration_cannot_extend_past_requested_last_bar` pass riêng (**1 passed**).
- Rà soát test inventory: baseline full-suite ghi nhận 209 pass; core, R1 và R2 trước đây đều pass riêng (12 core/contract, 167 R1/R2). Do vậy 91 lỗi baseline tập trung ở các file R3/tier3/tier4, không có bằng chứng hiện tại để quy chúng cho `midimaster/chords.py` hoặc `midimaster/routing.py`. Các module đó có coverage trong `tests/test_r1_upgrades.py` và các scenario cross-feature; cần dùng traceback hiện hành để chốt từng lỗi.
- Full suite sau thay đổi ngày 2026-12-11 lần đầu kết thúc: **300 passed, 2 failed trong 646.11s**. Failure: `test_f06_slash_bass_pc_bias_influences_bass_slot` và `test_f21_sf2_audition_load_and_render`.
- Đã sửa chord-bias grammar; 8 test chord-bias/R1/R2 liên quan pass focused. Full suite rerun trước đó bị dừng ở mốc 71% theo yêu cầu người dùng.
- **Đã xác minh (Full suite rerun hoàn tất ngày 2026-12-11):** `.\.venv\Scripts\python.exe -m pytest -q tests --tb=short` (loopback được phép) kết thúc với **301 passed, 1 failed trong 627.09s (0:10:27)**.
  - Lỗi chord-bias (`test_f06_slash_bass_pc_bias_influences_bass_slot`) đã hết hoàn toàn.
  - Failure duy nhất còn lại (xuất hiện ở mốc 71%): `tests/e2e/test_r3_tier1.py::test_f21_sf2_audition_load_and_render` (`tests/e2e/test_r3_tier1.py:941: assert data["sf2_engine_ready"] is True` → `assert False is True`). Phân loại **Rổ A (thiếu tính năng/asset thật)**: plugin chưa tích hợp SF2 loader/asset (`sf2_engine_ready=false`); giữ nguyên assertion, không sửa test để chấp nhận fallback synth.

- **Đã xác minh (SF2 engine/asset integration ngày 2026-12-11):**
  - Thêm asset `plugin/assets/MidiMasterPreview.sf2` (2,546 bytes, nhúng qua `MidiMasterAssets` trong `plugin/CMakeLists.txt`).
  - Tích hợp `TinySoundFont` (`tsf.h`) real-time safe (pre-allocate 64 voices, pre-init 16 channels, buffer interleaved cấp phát sẵn ở `prepareToPlay`) vào `MidiMasterAudioProcessor` với fallback sine synth khi file SF2 thiếu/hỏng.
  - Build `MidiMasterVST3_VST3`, `Vst3HostTest`, `MidiMasterUIProbe` thành công; cài đặt lại `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3`.
  - Kết quả kiểm thử sau sửa: `tests/e2e/test_r3_tier1.py` đạt **42 passed in 101.73s** (`test_f21_sf2_audition_load_and_render` pass với `sf2_engine_ready=True`); focused `test_r3_tier2.py -k f21` đạt **6/6 passed**; focused `test_tier3_cross_feature.py -k sf2` đạt **1/1 passed** (`audio_thread_violations=0`). Full-suite 302 tests chưa chạy lại sau thay đổi SF2 này.

### Việc tiếp theo, theo thứ tự

1. Chạy lại full suite (`.\.venv\Scripts\python.exe -m pytest -q tests --tb=short`) để xác nhận toàn bộ **302/302** pass sau tích hợp SF2.
2. Nghiệm thu checkpoint Kaggle mới (hiện đang train tới mốc `7000`, chưa tới `10000` và chưa có file checkpoint mới trên máy) khi train xong và nghiệm thu thủ công trong Cubase.
3. Tiếp tục C++ contract access và chuẩn bị cho Chặng 3 khi prototype ổn định.

## Inventory baseline 2026-12-10 và trạng thái mới nhất

- Baseline cũ: **34 lỗi Tier 1**, **38 lỗi Tier 2**, **14 lỗi cross-feature**, **5 lỗi Tier 4**; đây không phải số lỗi hiện hành.
- Tier 1 hiện hành: **42/42 passed trong 101.73s** (đã tích hợp SF2 engine/asset thật).
- Tier 2 hiện hành: **43/43 passed**.
- Tier 3 cross-feature hiện hành: **25 passed**.
- Tier 4 hiện hành: **12/12 passed trong 178.04s**.
- Full suite lần đầu sau cập nhật: **300 passed, 2 failed**; một lỗi chord-bias đã có fix và focused pass, một lỗi thiếu SF2 thật còn lại.
- **Full suite sau tích hợp Giai đoạn 4 (2026-12-12):** **308 passed trong 673.37s (0:11:13)**. Bao gồm ranked infill mặc định, preview/accept/export, GM SoundFont asset và các regression WebSocket.

Traceback baseline của `test_f17_zone1_geometry_and_studio_dark_render` từng cho thấy helper gọi nhầm host probe và PNG không hợp lệ. Lỗi đó đã được xử lý bằng executable `MidiMasterUIProbe.exe`, render editor thật và assertion F17 hiện pass. Không dùng lỗi harness lịch sử này để giải thích các feature failure khác.

## Thứ tự triage tiếp theo

1. Đã chốt full-suite result Giai đoạn 4 (**308 passed**), giữ riêng baseline 209/91 để đối chiếu.
2. Giữ regression coverage cho ranked infill/context, preview/accept/export, WebSocket và SoundFont.
3. Ghi nhận giới hạn còn lại: cần stress/TSan riêng cho toàn bộ audio callback; full suite không tự chứng minh mọi đường RT allocation-free.
4. **2026-12-12 (launcher):** thêm `tests/test_wait_for_sidecar.py` (**2 passed**) cho probe `/health` dùng bởi `Launch_MidiMaster_Standalone.bat`. Chưa chạy lại full suite sau thay đổi này; dự kiến **310 passed** nếu không có regression. Chạy full suite bằng `.venv` (có `websockets`/`jsonschema`), không dùng `D:\MidiMaster_Env`.
5. **2026-12-12 (device selection + DirectML):** thêm `tests/test_sidecar_device.py` (**7 passed**) cho catalog `/devices`, alias `gpu`/`directml`, lỗi rõ ràng khi thiếu CUDA/DirectML, tên adapter DirectML và chính sách `auto = CUDA → CPU` (DirectML chỉ dùng khi chọn tay). Đã xác minh DML thật trên Radeon 780M: load 2.5s, 8.8 tok/s so với CPU 16–20 tok/s ở 96 token; vì vậy `auto` **không** tự chọn DML. Kỳ vọng full suite: **317 passed** (310 + 7).

