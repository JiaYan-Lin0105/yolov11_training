YOLOv11 Training Scaffold
=========================

This repo provides a minimal training wrapper for a YOLO-style model using the
Ultralytics `YOLO` API. It is intended as a starting point for building and
training a custom "YOLOv11" model.

Files added:
- `train.py` - CLI wrapper that calls `ultralytics.YOLO(...).train(...)`
- `requirements.txt` - recommended Python dependencies
- `models/yolov11.yaml` - placeholder model config (edit to match desired arch)
- `data/data.yaml` - dataset description (YOLO format)

Quick start
-----------
1. Create a Python venv and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Prepare dataset in YOLO format:
- Images in a folder (e.g. `dataset/images/train`, `dataset/images/val`)
- Labels as `.txt` files next to images, each line: `<class> <x_center> <y_center> <width> <height>` normalized [0,1]
- Update `data/data.yaml` with correct paths, `nc`, and class `names`.

3. Train:

```powershell
python train.py --data data/data.yaml --cfg models/yolov11.yaml --epochs 50 --batch 16
```

Notes
-----
- The script uses `ultralytics.YOLO` API. If you prefer a custom PyTorch training
  loop, replace `train.py` contents accordingly.
- `models/yolov11.yaml` is a placeholder template; design your architecture there.
- You can pass a pretrained weight file (e.g. `yolov8n.pt`) to `--cfg` to fine-tune.

Need help?
-----------
Tell me which dataset and target classes you have and whether you want a
fully custom PyTorch training loop (not using Ultralytics). I can then:
- Generate a custom `models/yolov11.yaml` tuned to your classes and compute budget.
- Implement a native PyTorch training loop + eval script instead of Ultralytics.
