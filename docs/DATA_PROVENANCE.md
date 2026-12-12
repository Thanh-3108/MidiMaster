# Midi Master — Data Provenance & Licensing Manifest

Ghi nhận nguồn gốc, giấy phép và trạng thái thương mại hóa (`commercial_ok`) cho toàn bộ dữ liệu đã dùng trong pretrain và fine-tune.

| Nguồn | Đường dẫn cục bộ | Số lượng | Mục đích | Giấy phép / Ghi chú | `commercial_ok` |
|---|---|---:|---|---|---|
| `POP909-CL` | `D:\MidiMaster_Data\raw\pop909_cl` | ~909 bài (nhân bản) | Pretrain + 29% mix fine-tune | Bộ dữ liệu nghiên cứu học thuật (POP909); cần kiểm tra điều khoản nếu thương mại hóa | `unknown` |
| `Anthology-of-Chinese-Folk-Songs` | `D:\MidiMaster_Data\raw\chinese_folk` | 8,654 file (200 bài lọc ngũ cung) | Pretrain + fine-tune dân gian | Bộ dữ liệu nghiên cứu dân ca Trung Quốc; kiểm tra giấy phép gốc trước khi thương mại hóa | `unknown` |
| `MidiCaps` | `D:\MidiMaster_Data\raw\midicaps` | >160,000 bài | Pretrain đa nhạc cụ | Tập nghiên cứu MidiCaps; kiểm tra giấy phép từng nguồn con trước khi thương mại hóa | `unknown` |
| `ibiblio Vietnam MIDI` | `D:\MidiMaster_Data\raw\vietnam_folk` | 44 file sạch | Fine-tune giai điệu Việt | Lưu trữ cộng đồng `soc.culture.vietnamese` thập niên 1990; nhiều ca khúc có bản quyền tác giả | `false` |
| `NeuralNoteData` (Bolero tách từ YouTube) | `D:\MidiMaster_Data\folk_finetune\backup_NeuralNoteData_raw` / `bolero_neuralnote` | 20 raw / 12 cleaned | Fine-tune Bolero (`folk_bolero`) & nghiên cứu | Tách audio từ bản thu thương mại có bản quyền (Trường Vũ, Đan Nguyên, Chế Linh, Giao Linh, Quang Lê) | `false` |

> [!IMPORTANT]
> Khi chuẩn bị bản thương mại hóa (Chặng 4), mọi tập dữ liệu có `commercial_ok: false` (và `unknown` chưa xác minh bản quyền) phải được loại khỏi tập huấn luyện để train lại bản sạch.
