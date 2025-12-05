
import argparse
import sys
import subprocess
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv11 training wrapper (Ultralytics)")
    p.add_argument("--data", type=str, default="data/data.yaml", help="Path to data YAML (YOLO format)")
    p.add_argument("--cfg", type=str, default="./yolo11x.pt", help="Model config YAML or weights (e.g., models/yolov11.yaml or yolov11x.pt)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--project", type=str, default="runs/train", help="Project directory for outputs")
    p.add_argument("--name", type=str, default="yolov11_run")
    p.add_argument("--device", type=str, default=None, help="Device to use, e.g. 0 or 'cuda:0' or 'cpu'")
    p.add_argument("--tensorboard", action="store_true", help="Automatically launch TensorBoard pointing at the run directory")
    p.add_argument("--tb-port", type=int, default=6006, help="Port for TensorBoard (default: 6006)")
    return p.parse_args()


def main():
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception:
        print("Error: failed to import `ultralytics`.\nPlease install dependencies with:\n  pip install -r requirements.txt")
        raise

    model_source = args.cfg if args.cfg is not None else 'yolo11x.pt'

    print(f"Starting training with model={model_source}, data={args.data}")

    # If requested, launch TensorBoard pointing at the training run directory
    if args.tensorboard:
        tb_logdir = Path(args.project) / args.name
        # Ensure directory exists so TensorBoard has something to watch
        tb_logdir.mkdir(parents=True, exist_ok=True)
        tb_cmd = [
            sys.executable.replace('python.exe', 'tensorboard') if False else 'tensorboard',
            "--logdir",
            str(tb_logdir),
            "--port",
            str(args.tb_port),
        ]
        try:
            # Start TensorBoard as a background process
            tb_proc = subprocess.Popen(tb_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            print(f"Launched TensorBoard on port {args.tb_port} (logdir={tb_logdir})")
            # Give TensorBoard a short moment to start and create event files if needed
            time.sleep(1.0)
        except FileNotFoundError:
            print("TensorBoard executable not found. Install with `pip install tensorboard` or run it manually:")
            print(f"  tensorboard --logdir {tb_logdir} --port {args.tb_port}")
        except Exception as e:
            print(f"Failed to launch TensorBoard: {e}")

    model = YOLO(model_source)

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )
    if args.device is not None:
        train_kwargs['device'] = args.device

    print("Training parameters:")
    for k, v in train_kwargs.items():
        print(f"  {k}: {v}")

    # Call Ultralytics training API
    model.train(**train_kwargs)


if __name__ == '__main__':
    main()
