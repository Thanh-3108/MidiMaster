  # Midi Master — Deep Multi-Track Generative MIDI AI
  
  Mô hình Transformer tạo sinh đa nhạc cụ chuyên sâu cho MIDI (`RoPE + SwiGLU + GQA + KV-Cache`), hỗ trợ **140 nhạc cụ** (toàn bộ 128 General MIDI + Drum Kit + các nhạc cụ Á Đông & ensemble như **Erhu, Guzheng, Pipa, Dizi, Xiao, Violin 1/2, Viola, Violoncello, Piano, Flute, Classical Guitar, Bass Guitar, New Age Synth Counter/Arp**) cùng **7 Track Roles** (`MELODY_LEAD`, `COUNTER_ARP`, `HARMONY_PAD`, `ACCOMPANIMENT`, `ENSEMBLE_INNER`, `BASS`, `DRUMS`), biểu cảm **Velocity, Pitch Bend, Sustain Pedal, Chord Conditioning**, và **2 chế độ tạo sinh**:
  
  1. **Tạo sinh đa track từ đầu (Conditional Multi-Track Generation)**
  2. **Track Infilling (FIM — Điền thêm nhạc cụ AI vào bài MIDI có sẵn, ví dụ AI Drums, AI Counter/Arp, Erhu, Guzheng...)**
  
  ## Cấu trúc thư mục
  - `midimaster/instruments.py` — Ontology 140 nhạc cụ + 7 Track Roles + Preset 13 track từ ảnh mẫu (`IMAGE_ENSEMBLE_PRESET`)
  - `midimaster/tokenizer.py` — Tokenizer đa track 24 TPB hỗ trợ chord, biểu cảm và FIM
  - `midimaster/model.py` — Kiến trúc Transformer (hỗ trợ AMD DirectML, NVIDIA CUDA, CPU)
  - `midimaster/data_pipeline.py` — Tải và xử lý POP909, Anthology of Chinese Folk Songs, và MidiCaps (168k+ MIDI)
  - `midimaster/train.py` — Training loop có validation, checkpointing `.safetensors`
  - `midimaster/generate.py` — Inference engine có Grammar Masking đảm bảo đúng ngữ pháp MIDI
  - `scripts/prepare_data.py`, `scripts/train_local.py`, `scripts/generate_midi.py`, `scripts/cloud_train.py`
  
  ## Hướng dẫn nhanh (trên máy Windows hiện tại với môi trường `D:\MidiMaster_Env`)
  ```powershell
  # 1. Chạy unit tests
  .\.venv\Scripts\python.exe -m pytest -q
  
  # 2. Chuẩn bị dữ liệu (tải về D:\MidiMaster_Data)
  .\.venv\Scripts\python.exe scripts\prepare_data.py
  
  # 3. Train trên máy cục bộ (CPU AVX-512 bfloat16 tự động, có thể resume bất kỳ lúc nào)
  .\.venv\Scripts\python.exe scripts\train_local.py --profile small --device auto --batch-size 4 --grad-accum 1 --max-steps 5000
  
  # 4. Tạo sinh MIDI 13 nhạc cụ (preset giống ảnh)
  .\.venv\Scripts\python.exe scripts\generate_midi.py --ckpt D:\MidiMaster_Data\checkpoints\small\best --preset image_ensemble --bars 16 --out D:\MidiMaster_Data\outputs\demo.mid
  ```
  
  ### Cài môi trường Python và chạy sidecar
  
  ```powershell
  # Chỉ cần tạo venv khi .venv chưa tồn tại
  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements-sidecar.txt
  
  # Để chạy unit tests có kiểm tra JSON Schema
  .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
  
  # Nạp checkpoint đã tải về rồi khởi chạy API trên localhost
  $env:MIDIMASTER_CHECKPOINT = (Resolve-Path .\best-20261210T094356Z-1-001\best).Path
  .\.venv\Scripts\python.exe -m sidecar --host 127.0.0.1 --port 8765
  ```
  
  Nếu chưa đặt `MIDIMASTER_CHECKPOINT`, sidecar khởi động bằng model fallback `tiny`. API chính gồm `GET /health`, `GET /devices`, `GET /presets`, `POST /models/load`, `POST /midi/import`, `POST /midi/detect-chords`, `POST /generate`, `POST /midi/export`, cùng tiến độ WebSocket tại `/ws/jobs/{job_id}`. Sidecar chỉ bind vào loopback theo mặc định.

  ### Chọn thiết bị suy luận (CPU / CUDA / DirectML)

  Mặc định `MIDIMASTER_DEVICE=auto` (CUDA nếu có, ngược lại CPU). Trong Standalone/plugin, dropdown ở header cho phép đổi giữa `Auto`, `CPU`, `GPU (CUDA)`, `GPU (DirectML)`; backend không khả dụng sẽ bị disable theo `GET /devices`.

  Với GPU AMD/Intel trên Windows, tạo môi trường DirectML riêng (`torch-directml` chỉ đi với torch 2.4.1):

  ```powershell
  py -3.11 -m venv D:\MidiMaster_Env_DML
  D:\MidiMaster_Env_DML\Scripts\python.exe -m pip install -r requirements-sidecar-dml.txt
  $env:MIDIMASTER_DEVICE = "dml"
  D:\MidiMaster_Env_DML\Scripts\python.exe -m sidecar
  ```

  `auto` cố ý không tự chọn DirectML: decode từng token trên iGPU (ví dụ Radeon 780M) chậm hơn CPU (8.8 so với ~20 tok/s), nhưng DirectML hữu ích khi muốn giải phóng CPU cho DAW hoặc trên GPU rời. Đổi thiết bị trong UI sẽ reload model qua `/models/load`.
  
  ### Build VST3 cho Cubase
  
  ```powershell
  cmake -S plugin -B D:\MidiMaster_Build -G Ninja -DCMAKE_MAKE_PROGRAM=D:\Tools\ninja\ninja.exe -DJUCE_DIR=D:\JUCE
  cmake --build D:\MidiMaster_Build --config Release --parallel 4
  ```
  
  Build copy plugin vào `%LOCALAPPDATA%\Programs\Common\VST3\MidiMaster.vst3` để Cubase quét. Khởi động sidecar trước khi bấm Generate trong plugin.
  
  ## Scale lên Cloud GPU (Colab / Kaggle / RunPod / Vast.ai)
  Upload repo lên Colab/RunPod (A100/L4/T4) và chạy:
  ```bash
  pip install torch symusic datasets huggingface_hub safetensors tqdm pyyaml numpy
  python scripts/cloud_train.py --profile medium --batch-size 16 --grad-accum 4 --max-steps 30000
  ```
