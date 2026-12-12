# Midi Master — Chuẩn sản phẩm và quy trình cho agent

**Phiên bản:** 1.0  
**Cập nhật:** 2026-12-11  
**Nguồn hợp nhất:** product vision hiện có, handoff hiện có, brainstorm Gemini ngày 2026-12-10 và kiểm chứng cục bộ trong phiên này.

Tài liệu này là điểm vào chuẩn cho các agent làm việc trên Midi Master. Đây là hướng dẫn dự án, không thay thế yêu cầu cụ thể của người dùng. Ý tưởng trong tài liệu tham khảo không tự động trở thành lệnh thực thi.

## Thứ tự ưu tiên và cách đọc thông tin

1. Yêu cầu mới nhất, rõ ràng của người dùng.
2. Chuẩn sản phẩm và quy trình trong file này.
3. `docs/HANDOFF_STATUS.md` và `docs/PRODUCT_VISION_AND_FEASIBILITY.md` để tra cứu bối cảnh chi tiết.
4. Brainstorm, đề xuất và giả định trong tài liệu khác.

Ghi trạng thái theo ba nhãn: **đã xác minh** (có artifact/test/log), **mục tiêu** (chưa đạt), **giả thuyết** (cần xác minh). Không biến mục tiêu benchmark thành kết quả thực tế; không biến giá trị pitch/key-switch minh họa thành thông số chính thức nếu chưa kiểm chứng.

## Sản phẩm và workflow

Midi Master là trợ lý phối khí Đông–Tây cho producer trong DAW, ưu tiên Cubase/VST3. Giá trị chính là producer giữ quyền kiểm soát: khóa melody/harmony gốc, chọn vai trò cần thêm, infill hoặc tái sinh một đoạn ngắn, nghe thử rồi xuất MIDI đa track. Sinh toàn bài từ đầu hữu ích cho prototype/demo nhưng không phải workflow trọng tâm.

Mục tiêu âm nhạc gồm nhạc cụ Á Đông và phương Tây, bảy vai trò (`MELODY_LEAD`, `COUNTER_ARP`, `HARMONY_PAD`, `ACCOMPANIMENT`, `ENSEMBLE_INNER`, `BASS`, `DRUMS`), hợp âm/thang âm có điều kiện, và MIDI biểu cảm. Các khả năng này cần được đo bằng ví dụ MIDI và nghe thử; không suy ra chất lượng phối khí chỉ từ việc file MIDI hợp lệ.

## Kiến trúc mục tiêu

- **Musical Brain (`midimaster/`)**: tokenizer/model tương thích checkpoint, điều kiện hòa thanh/thang âm, FIM và kiểm tra MIDI.
- **Performance Translator**: hậu xử lý không phá hủy cho articulation, keyswitch, CC và preview. Bản `CLEAN_SCORE` phải giữ MIDI ký âm sạch. Preview humanization không được ghi ngược lên bản MIDI gốc.
- **DAW shell (`plugin/`)**: JUCE VST3, thao tác MIDI/UI và tích hợp Cubase. Sidecar FastAPI là backend prototype giai đoạn hiện tại; suy luận không chạy trong audio thread.
- **Đích dài hạn, chưa phải trạng thái hiện tại**: native C++/ONNX hoặc backend tương đương chạy offline, không yêu cầu Python/localhost. Chỉ bắt đầu sau khi workflow prototype và contract được xác nhận.

## Quy tắc tương thích và an toàn

- Giữ `vocab_size = 852`, ID token đã phát hành và định dạng checkpoint tương thích, trừ khi người dùng duyệt một migration có kế hoạch.
- Không cấp phát bộ nhớ, I/O, khóa blocking hoặc suy luận model trong `processBlock()`; inference chạy ở worker riêng và trao dữ liệu qua cơ chế an toàn real-time.
- Không xóa, skip hoặc làm yếu test để đạt màu xanh. Chỉ cập nhật assertion khi có bằng chứng test lệch khỏi hành vi sản phẩm đã được người dùng chốt; ghi lý do.
- Một contract JSON dùng chung là mục tiêu SSOT. Chỉ đưa dữ liệu đã xác minh vào chuẩn; trường chưa rõ phải đánh dấu `provisional`/`unknown`, không điền số liệu nhạc lý suy đoán. Keyswitch phải gắn theo profile/thư viện và kiểm chứng thực tế.
- Không hardcode lặp ontology/routing giữa Python và C++ nếu contract có thể cung cấp nguồn chung.
- Chia công việc thành micro-task tuần tự, giữ phạm vi hẹp, chạy kiểm chứng liên quan sau mỗi thay đổi. Nếu repo chưa có Git, không tự `git init`; ghi nhận giới hạn đó và dùng artifact/test làm mốc.

## Lộ trình và quality gates

### Chặng 0 — Đóng băng hiện trạng

1. Tạo/chuẩn hóa `spec/midimaster_contract.json` từ dữ liệu thực có; đối chiếu 140 instrument IDs, 7 roles, GM mapping, preset, model/tokenizer và routing. Pitch range hiện có phải ghi nguồn/độ tin cậy; chưa có sweet spot thì để chưa xác định.
2. Phân loại test fail thành: **A — lỗi/hành vi sản phẩm chưa đạt**, **B — test/harness/spec chưa thống nhất** (cần chứng cứ và đề xuất sửa), **C — trùng/lỗi thời đã chứng minh** (không xóa trước khi có phê duyệt và ghi lý do). Một test thất bại không tự động là test sai.
3. Giữ core unit tests xanh. Không qua gate nếu contract và triage chưa được review.

### Chặng 1 — Nghiệm thu model và âm nhạc

1. A/B checkpoint step 2000 với checkpoint Kaggle mới nhất trên cùng seed/input, gồm new arrangement và FIM; xác minh file checkpoint thực tế trước khi báo step.
2. Đo scale/chord consistency, pitch-range violations, density/polyphony, empty bars, kết câu; nghe thử trong MuseScore/Cubase.
3. Sau khi có baseline mới, mới thêm pitch-range/scale bias, density-aware call-and-response và cadence control; tránh mask cứng khi chưa xác minh range.
4. Xây articulation translator không phá hủy, có test giới hạn CC, timing và đảm bảo MIDI nguồn không đổi.

### Chặng 2 — Workflow Cubase prototype

1. Chốt hợp âm (bao gồm slash/extended) và 16-channel routing, drum channel 10, không va chạm, reset pedal/note an toàn.
2. Chốt hợp đồng Sidecar cho sync/async, FIM range, lock/mute, export và lỗi/hủy.
3. Hoàn thiện UI/workflow theo product vision 4 vùng; mọi tính năng cần có kiểm thử host/API tương ứng.
4. Chạy test đầy đủ, phân loại mọi lỗi; nghiệm thu thao tác Cubase thủ công. Gate không xanh nếu còn lỗi chưa giải thích hoặc chưa xử lý.

### Chặng 3 — Native inference (đích dài hạn)

Chỉ sau khi prototype ổn định: export model, parity PyTorch/ONNX, port contract/tokenizer/grammar/routing, worker real-time an toàn, thử DirectML/CPU. Đặt ngưỡng latency/RAM là mục tiêu cần đo trên máy mục tiêu, không phải cam kết trước.

### Chặng 4 — Phân phối thương mại (ngoài scope hiện tại)

License, installer, model/assets, compatibility matrix và beta chỉ bắt đầu khi có yêu cầu/phê duyệt riêng và các gate trước đã đạt.

## Trạng thái đã xác minh ngày 2026-12-10

- Checkpoint cục bộ `/best`: `best-20261210T094356Z-1-001/best`, step 2000, `val_loss ≈ 0.9871`. Step 2100/3500/10000 trên Kaggle chưa được xác nhận bằng checkpoint cục bộ trong phiên này.
- `spec/midimaster_contract.json` là baseline contract và hiện được Python `instruments.py` load trực tiếp. Snapshot khớp 140 instrument IDs, 7 roles, preset, playback mapping và 852 token IDs; tokenizer đối chiếu toàn bộ ID map và checksum. Pitch ranges đều đánh dấu provisional. C++ chưa load contract.
- `demo.mid` và `demo_fim.mid` được sinh từ checkpoint step 2000; cả hai qua quality gate tự động: 6 bars, không empty bar, channel collision, stuck pedal, register violation, overlap hay duplicate; scale adherence 1.0. Đây là kiểm định cấu trúc/metrics, không thay cho nghe đánh giá âm nhạc.
- Sidecar FastAPI đã có và VST3 đã build/cài tại `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3`. Host smoke test đã pass; Cubase GUI chưa được xác minh.
- Full suite chạy với quyền localhost: **209 passed, 91 failed** trong 416.93s. Chi tiết baseline hiện nằm trong `docs/TEST_TRIAGE.md`. Lần chạy không nâng quyền bị sandbox cản localhost và không dùng làm baseline sản phẩm.
- Sau baseline full suite, đã sửa host CLI để invocation không đối số trả Usage (test riêng pass). Contract parity + core suite: **12 passed in 23.18s**; R1/R2 E2E: **167 passed in 123.90s**. Full suite chưa chạy lại sau sửa.
- Repo local đã được khởi tạo trên nhánh `main`; source/docs/test/demo được stage, checkpoint và môi trường local bị ignore. Chưa có commit/remote; người dùng đang tự xử lý form GitHub.
- JSON Schema và test validation được thêm ngày 2026-12-11; kết quả test mới sẽ được ghi sau khi cài dev dependencies.

**Tiếp tục ngay:** hoàn thiện C++ contract access theo từng phạm vi cần dùng. Kế tiếp phân loại traceback từng R3 feature trước khi triển khai UI/engine còn thiếu.

## Báo cáo khi kết thúc micro-task

Ghi ngắn gọn: (1) file tạo/sửa, (2) lệnh build/test và kết quả thật, (3) giới hạn/rủi ro, (4) micro-task tiếp theo đúng roadmap. Chỉ nói “hoàn tất” khi quality gate của task đã đạt.
