"""Parameter study: change one setting at a time, train, enhance, score, and collect the results."""
import argparse
import csv
import tempfile
from pathlib import Path

from dataset import TrainDataset
from enhance import enhance_folder, load_model
from evaluate import evaluate_folders
from model import get_device
from train import train

# (name, changes). Everything not listed keeps its normal value:
# 8 curve steps, learning rate 1e-4, loss weights spatial 1, exposure 10, color 5, smoothness 200.
VARIATIONS = [
    ("baseline", {}),
    ("steps_4", {"iterations": 4}),
    ("steps_6", {"iterations": 6}),
    ("steps_10", {"iterations": 10}),
    ("lr_1e-3", {"lr": 1e-3}),
    ("lr_1e-5", {"lr": 1e-5}),
    ("spatial_0.5", {"weights": {"spatial": 0.5}}),
    ("spatial_2", {"weights": {"spatial": 2}}),
    ("exposure_5", {"weights": {"exposure": 5}}),
    ("exposure_20", {"weights": {"exposure": 20}}),
    ("color_2.5", {"weights": {"color": 2.5}}),
    ("color_10", {"weights": {"color": 10}}),
    ("smoothness_100", {"weights": {"smoothness": 100}}),
    ("smoothness_400", {"weights": {"smoothness": 400}}),
]

COLUMNS = ["setting", "final_loss", "psnr", "ssim", "mae"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train", help="folder of training photos")
    parser.add_argument("--test_low", required=True, help="folder of dark test photos")
    parser.add_argument("--test_ref", required=True, help="folder of bright reference photos")
    parser.add_argument("--epochs", type=int, default=30, help="epochs for each training run")
    parser.add_argument("--size", type=int, default=256, help="training photos are resized to size x size")
    parser.add_argument("--max_side", type=int, default=1200, help="shrink bigger test photos (0 = never)")
    parser.add_argument("--limit", type=int, default=100, help="score only the first N test photos (0 = all)")
    parser.add_argument("--runs", default="checkpoints/study", help="folder for the trained networks")
    parser.add_argument("--csv", default="study_results.csv", help="where to save the results table")
    args = parser.parse_args()

    device = get_device()
    dataset = TrainDataset(args.train, size=args.size)
    rows = []

    for name, changes in VARIATIONS:
        print(f"\n=== {name} ===")
        model_path = Path(args.runs) / f"{name}.pth"
        final_loss = train(dataset, model_path, epochs=args.epochs, **changes)

        model = load_model(model_path, device)
        with tempfile.TemporaryDirectory() as tmp:
            enhance_folder(model, args.test_low, tmp, device,
                           max_side=args.max_side, limit=args.limit)
            summary, _ = evaluate_folders(tmp, args.test_ref, limit=args.limit)
        rows.append([name, final_loss, summary["psnr"], summary["ssim"], summary["mae"]])

        # Save after every run so nothing is lost if the study is stopped early.
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows)

    print("\nsetting          final_loss    PSNR     SSIM     MAE")
    for name, loss, psnr, ssim, mae in rows:
        print(f"{name:<16} {loss:>10.4f} {psnr:>8.2f} {ssim:>8.3f} {mae:>8.2f}")
    print(f"\nSaved the table to {args.csv}")
"""Experiments: compare with classic brightening methods, change or remove one part of Zero-DCE at a time,
and time every method. Each row is scored on the same test photos."""
import argparse
import csv
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import color, exposure

from dataset import TrainDataset, list_images, load_rgb
from enhance import enhance_folder, load_model
from evaluate import evaluate_folders
from model import get_device
from train import train

# Classic brightening methods that need no training.
CLASSIC = ["gamma_0.4", "histogram_equalization", "clahe"]

# (name, changes). Everything not listed keeps its normal value:
# 8 curve steps, 32 kernels per layer, loss weights spatial 1, exposure 10, color 5, smoothness 200.
VARIATIONS = [
    ("baseline", {}),
    ("steps_4", {"iterations": 4}),
    ("steps_6", {"iterations": 6}),
    ("steps_10", {"iterations": 10}),
    ("width_16", {"channels": 16}),
    ("width_64", {"channels": 64}),
    ("no_spatial", {"weights": {"spatial": 0}}),
    ("no_exposure", {"weights": {"exposure": 0}}),
    ("no_color", {"weights": {"color": 0}}),
    ("no_smoothness", {"weights": {"smoothness": 0}}),
]

COLUMNS = ["setting", "final_loss", "psnr", "ssim", "mae", "ms_per_photo"]


def brighten_classic(photo, method):
    """Brighten a photo (floats from 0 to 1) with a classic method."""
    if method == "gamma_0.4":
        return photo ** 0.4
    hsv = color.rgb2hsv(photo)  # change only the brightness, so the colors stay
    if method == "histogram_equalization":
        hsv[..., 2] = exposure.equalize_hist(hsv[..., 2])
    else:
        hsv[..., 2] = exposure.equalize_adapthist(hsv[..., 2])
    return color.hsv2rgb(hsv)


def enhance_classic(method, input_dir, output_dir, max_side=1200, limit=None):
    """Brighten a folder of photos with a classic method. Returns the average seconds per photo."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    paths = list_images(input_dir)
    if limit:
        paths = paths[:limit]
    total_seconds = 0.0
    for path in paths:
        photo = np.asarray(load_rgb(path, max_side=max_side), dtype=np.float64) / 255.0
        start = time.perf_counter()
        result = brighten_classic(photo, method)
        total_seconds += time.perf_counter() - start
        out_path = output_dir / path.relative_to(input_dir).with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.clip(result, 0, 1) * 255).round().astype(np.uint8)).save(out_path)
    return total_seconds / len(paths)


def save_table(rows, path):
    # Saved after every run so nothing is lost if the study is stopped early.
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train", help="folder of training photos")
    parser.add_argument("--test_low", required=True, help="folder of dark test photos")
    parser.add_argument("--test_ref", required=True, help="folder of bright reference photos")
    parser.add_argument("--epochs", type=int, default=30, help="epochs for each training run")
    parser.add_argument("--size", type=int, default=256, help="training photos are resized to size x size")
    parser.add_argument("--max_side", type=int, default=1200, help="shrink bigger test photos (0 = never)")
    parser.add_argument("--limit", type=int, default=100, help="score only the first N test photos (0 = all)")
    parser.add_argument("--runs", default="checkpoints/study", help="folder for the trained networks")
    parser.add_argument("--csv", default="study_results.csv", help="where to save the results table")
    args = parser.parse_args()

    rows = []

    for method in CLASSIC:
        print(f"\n=== {method} ===")
        with tempfile.TemporaryDirectory() as tmp:
            seconds = enhance_classic(method, args.test_low, tmp, args.max_side, args.limit)
            summary, _ = evaluate_folders(tmp, args.test_ref, limit=args.limit)
        rows.append([method, float("nan"), summary["psnr"], summary["ssim"], summary["mae"], seconds * 1000])
        save_table(rows, args.csv)

    device = get_device()
    dataset = TrainDataset(args.train, size=args.size)
    for name, changes in VARIATIONS:
        print(f"\n=== {name} ===")
        model_path = Path(args.runs) / f"{name}.pth"
        final_loss = train(dataset, model_path, epochs=args.epochs, **changes)

        model = load_model(model_path, device)
        with tempfile.TemporaryDirectory() as tmp:
            seconds = enhance_folder(model, args.test_low, tmp, device,
                                     max_side=args.max_side, limit=args.limit)
            summary, _ = evaluate_folders(tmp, args.test_ref, limit=args.limit)
        rows.append([name, final_loss, summary["psnr"], summary["ssim"], summary["mae"], seconds * 1000])
        save_table(rows, args.csv)

    print("\nsetting                 final_loss    PSNR     SSIM     MAE   ms/photo")
    for name, loss, psnr, ssim, mae, ms in rows:
        print(f"{name:<23} {loss:>10.4f} {psnr:>8.2f} {ssim:>8.3f} {mae:>8.2f} {ms:>9.1f}")
    print(f"\nSaved the table to {args.csv}")