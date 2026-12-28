# face-blur-tool

Automatic face detection and anonymisation CLI. Detects faces with
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(OpenCV Zoo, MIT License) and covers them with a mosaic, Gaussian blur, or a
solid box — for still images and for video (frame by frame). Runs fully
offline on CPU; no cloud upload, no account, no API key.

## Features

- Image (`.jpg .png .bmp .webp .tiff`) and video (`.mp4 .mov .avi .mkv .webm`)
  input/output.
- Three anonymisation styles: `mosaic` (adjustable pixel size), `blur`
  (adjustable kernel), `solid`.
- Adjustable detection confidence threshold, NMS threshold, and padding
  margin around each face.
- Large frames are downscaled for detection (YuNet is trained for faces of
  roughly 10×10–300×300 px), then boxes are mapped back to full resolution.
- Model weights are **not** in this repo; a download script fetches them from
  OpenCV Zoo and verifies a pinned SHA-256 before use.
- Optional `--json` report listing detected boxes and scores.

## Install

```bash
git clone https://github.com/goodleeseo/face-blur-tool.git
cd face-blur-tool
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py   # downloads + SHA-256-verifies the model
```

Or install as a package: `pip install .` (provides the `face-blur` command;
still run the model download once, or pass `--download-model`).

Requirements: Python ≥ 3.9, OpenCV ≥ 4.8 (`opencv-python-headless`), NumPy.

## Model

| Item | Value |
|---|---|
| File | `face_detection_yunet_2023mar.onnx` (232,589 bytes) |
| Source | https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx |
| SHA-256 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| License | MIT (Copyright © 2020 Shiqi Yu) — see [NOTICE](NOTICE) |

Default model path is `./models/face_detection_yunet_2023mar.onnx`; override
with `--model PATH` or the `FACE_BLUR_MODEL` environment variable.

## Usage

```bash
# Mosaic faces in a photo
python -m face_blur_tool photo.jpg photo_blurred.jpg

# Stronger mosaic, lower detection threshold (catch more faces)
python -m face_blur_tool photo.jpg out.jpg --pixel-size 24 --score-threshold 0.5

# Gaussian blur instead
python -m face_blur_tool photo.jpg out.jpg --mode blur --blur-kernel 71

# Video (processed frame by frame; audio track is not preserved)
python -m face_blur_tool clip.mp4 clip_blurred.mp4 --json

# Download the model on first run if missing
python -m face_blur_tool photo.jpg out.jpg --download-model
```

Options: `--mode {mosaic,blur,solid}`, `--pixel-size`, `--blur-kernel`,
`--score-threshold`, `--nms-threshold`, `--padding`, `--model`,
`--download-model`, `--json`. See `python -m face_blur_tool --help`.

## Verification

Tested on a public-domain official portrait (Wikimedia Commons,
"President Barack Obama.jpg", Official White House Photo by Pete Souza,
public domain; the image itself is not committed to this repo), resized to
960×1199:

- Detected **1 face**, box `(x=360, y=85, w=223, h=322)`, score **0.951**.
- Mosaic (`--pixel-size 16`): face-ROI mean absolute pixel change **18.65**
  (0–255 scale), mean gradient magnitude dropped **80.7%**
  (9.19 → 1.78), Laplacian variance dropped **74.6%**.
- Blur (`--mode blur`): ROI Laplacian variance dropped **99.9%**
  (1605.5 → 2.3), gradient magnitude dropped **88.7%**.
- Video: a 2 s / 20-frame clip derived from the same image was processed
  with **20/20 frames** detecting the face; output kept 480×600 @ 10 fps.

Run the test suite (model-dependent test is skipped until the model is
downloaded):

```bash
pip install pytest
python -m pytest tests/ -v
```

## Limitations (honest list)

- **Missed detections happen.** Profile/side faces, very small faces
  (< ~10 px), heavy occlusion (masks, hands, hair), extreme angles, and
  poor lighting can all cause a face to be missed. This tool reduces
  exposure; it does not guarantee anonymity. Always eyeball the output
  before publishing, especially for sensitive material.
- Lowering `--score-threshold` catches more faces but adds false positives
  (non-face regions get blurred too).
- Video output drops the audio track and re-encodes with the `mp4v` codec;
  remux audio with ffmpeg afterwards if you need it.
- Detection is per-frame with no tracking, so a face missed in one frame
  stays visible in that frame.
- Mosaic/blur strength is fixed in pixels, not relative to face size: a
  large face may need a bigger `--pixel-size` to be unrecognisable.

## 繁體中文說明

自動偵測人臉並打馬賽克／模糊的命令列工具，圖片與影片（逐幀）都支援，
全程在本機 CPU 離線執行，不上傳雲端、不需帳號或 API key。偵測模型是
OpenCV Zoo 的 YuNet（MIT 授權），權重不放在 repo 裡，用
`python scripts/download_model.py` 下載並以 SHA-256 驗證。

```bash
pip install -r requirements.txt
python scripts/download_model.py
python -m face_blur_tool 輸入.jpg 輸出.jpg                 # 馬賽克
python -m face_blur_tool 輸入.mp4 輸出.mp4 --mode blur     # 影片＋模糊
```

可調參數：`--pixel-size`（馬賽克大小）、`--blur-kernel`（模糊強度）、
`--score-threshold`（偵測門檻，越低抓越多但誤判也越多）、`--padding`
（臉周圍多遮的邊距）。限制：側臉、小臉、遮擋、光線差都可能漏偵，
發布前請務必自己檢查輸出；影片輸出不保留音軌。

## License

MIT — see [LICENSE](LICENSE). Third-party components (YuNet model, OpenCV,
NumPy) are listed in [NOTICE](NOTICE).
