# Hướng dẫn Fine-tune MidiMaster trên Kaggle GPU T4 x2

Bộ công cụ fine-tune giữ nguyên kiến trúc **`MidiMasterModel medium` (`vocab_size=852`)** để checkpoint sau khi train trên Kaggle chạy thẳng lại vào Standalone / VST3 Sidecar mà không cần đổi tokenizer hay UI.

## 1. Thành phần "đồ hàng" Dataset (`scripts/prepare_kaggle_finetune.py`)

Script tự tải và gộp các nguồn MIDI sạch trực tiếp trên Kaggle (không cần upload 10GB từ máy lên):

1. **`POP909-CL`**: 909 bài pop/ballad chuẩn giai điệu + đệm piano + hòa âm.
2. **`Anthology of Chinese Folk Songs`**: 200+ bài dân ca ngũ cung Á Đông (giúp giữ màu sắc ngũ cung/nhạc cụ dân tộc).
3. **`ComMU` (`POZAlabs/ComMU-code`)**: 11,144 đoạn phối khí đa nhạc cụ do nhạc sĩ sáng tác, phân tách rõ role/chord/rhythm.
4. **`GigaMIDI curated` (`Metacreation/GigaMIDI`)**: stream từ HuggingFace và lọc các bài đa nhạc cụ (`>= 3` track, `>= 48` nốt), mặc định 4,000 bài (có thể tăng/giảm qua `--max-gigamidi`).
5. **Custom Dataset cục bộ (tùy chọn)**: nếu muốn giữ chất Bolero / nhạc Việt đã lọc trên máy (`D:\MidiMaster_Data\folk_finetune\raw_curated` + `NeuralNoteData/`), bạn chỉ cần zip 2 thư mục này (~2–5 MB) và upload thành Kaggle Dataset `/kaggle/input/midimaster-folk/`.

Cấu hình tokenize cho fine-tune infill:
- `fim_probability = 0.55` (tăng tỉ lệ mẫu FIM infilling).
- `pitch_augment_range = 3` (dịch giọng ±3 bán cung để model bám hòa âm ở nhiều tông khác nhau, không bị lệ thuộc 1 tông cố định).
- `max_chunk_tokens = 960` (vừa khít `seq_len = 2048` / `1024`).

## 2. Cấu hình Train trên Kaggle GPU T4 x2 (`scripts/train_kaggle_ddp.py`)

- **Phân tán 2 GPU:** `torchrun --standalone --nproc_per_node=2 scripts/train_kaggle_ddp.py`
- **Batch hiệu dụng:** `batch_size=4` × `grad_accum=8` × `2 GPUs` = **64 sequences / step**.
- **Chống tràn VRAM 16GB của T4:** bật `gradient_checkpointing=True` mặc định.
- **Learning rate fine-tune:** `5e-5` (warmup `200`, cosine decay về `5e-6`, `max_steps=4000`) để cập nhật kỹ năng phối khí/infill mà không làm quên kiến thức nền từ `step 10000` / `medium_folk_bolero`.
- **Khởi tạo từ checkpoint có sẵn:** truyền `--base-ckpt /kaggle/input/midimaster-ckpt/best` (chỉ cần upload thư mục `best/` từ `D:\MidiMaster_Data\checkpoints\medium_folk_bolero\best` hoặc `medium_step10000\best`, nặng ~387 MB). Nếu phiên Kaggle bị ngắt giữa chừng, chạy lại cell sẽ tự resume từ `latest/`.

## 3. Quy trình chạy nhanh trên Kaggle

1. Tạo một Kaggle Private Dataset chứa `best/` (`model.safetensors`, `config.json`...) và (nếu muốn) `raw_curated/`.
2. Import [MidiMaster_Kaggle_T4x2_Finetune.ipynb](../MidiMaster_Kaggle_T4x2_Finetune.ipynb) lên Kaggle, chọn Accelerator **`GPU T4 x2`** và bật **Internet On**.
3. Attach Kaggle Dataset vừa tạo vào notebook, chỉnh lại `BASE_CKPT` / `CUSTOM_MIDI_DIR` nếu khác tên, rồi **Run All**.
4. Cuối phiên tải `/kaggle/working/medium_finetuned_best.zip` về giải nén vào `D:\MidiMaster_Data\checkpoints\` và trỏ `Launch_MidiMaster_Standalone.bat` (hoặc Sidecar) tới checkpoint mới để A/B test với bản cũ.
