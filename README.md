# PureStem Studio — App Tách Lời & Beat Lossless Chuẩn Phòng Thu cho iPhone

Ứng dụng web PWA tối ưu cho iPhone giúp tách lời lấy beat **giữ nguyên chất lượng nhạc gốc (WAV Lossless 24-bit/16-bit PCM)**, đổi Tone/BPM độc lập, lặp đoạn A–B, thu âm hát thử Karaoke bằng mic iPhone và hỗ trợ **AI BS-RoFormer / Meta HTDemucs v4 + Dán link YouTube trực tiếp**.

## 1. Mở trên iPhone như App thật
- Truy cập: **https://annguyennguyentrai2901-beep.github.io/purestem-studio/** bằng **Safari** trên iPhone.
- Bấm **Chia sẻ (↑) → Thêm vào Màn hình chính (Add to Home Screen)**.

## 2. Chế độ sử dụng
1. **Chế độ Offline tức thì trên iPhone (Không cần server):**
   - Chọn trực tiếp file nhạc (**WAV, FLAC, M4A, MP3**) hoặc **Video MP4/MOV** (tự tách tiếng từ video không cần app chuyển đổi).
   - Tách bằng **STFT Stereo Spectral Center Masking + Residual Lossless** (giữ nguyên sub-bass `<165Hz` & không gian stereo).
2. **Chế độ AI Phòng Thu & Dán Link YouTube (Miễn phí với Google Colab T4 GPU):**
   - Mở trực tiếp notebook: [Mở trên Google Colab](https://colab.research.google.com/github/annguyennguyentrai2901-beep/purestem-studio/blob/main/backend/colab_free_gpu_server.ipynb)
   - Chọn **Runtime → Change runtime type → T4 GPU** → **Run all**.
   - Dán đường link `https://xxxx.trycloudflare.com` vào tab **Xuất & AI** trên iPhone để bật **BS-RoFormer / HTDemucs v4** & **dán link YouTube tách beat trực tiếp**!

## 3. Tự chạy Backend AI trên máy tính / Hugging Face Spaces
```bash
cd backend
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000
```
Hoặc deploy `backend/Dockerfile` trực tiếp lên **Hugging Face Spaces (Docker)**.
