"""Score brightened photos against their bright reference photos."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dataset import list_images


def _key(path, root):
    """Photos are matched by file name (without the extension)."""
    return str(path.relative_to(root).with_suffix("")).lower()


def _fit_reference(reference, result):
    """Resize the reference to the result's size.

    Some photos are stored sideways in one folder and upright in the other. When one is landscape and the
    other portrait, the reference is turned a quarter turn (whichever way matches the result better).
    """
    height, width = result.shape[:2]
    if (reference.width > reference.height) == (width > height):
        candidates = [reference]
    else:
        candidates = [reference.transpose(Image.Transpose.ROTATE_90), reference.transpose(Image.Transpose.ROTATE_270)]
    best, best_score = None, -1.0
    for candidate in candidates:
        if candidate.size != (width, height):
            candidate = candidate.resize((width, height), Image.Resampling.LANCZOS)
        candidate = np.asarray(candidate)
        score = peak_signal_noise_ratio(candidate, result, data_range=255)
        if score > best_score:
            best, best_score = candidate, score
    return best


def evaluate_folders(results_dir, reference_dir, limit=None):
    """Average peak signal-to-noise ratio, structural similarity and mean absolute error.

    If a reference photo is a different size from the result, the reference is resized to match (and turned a
    quarter turn first if it is stored sideways compared with the result).
    Returns (summary, rows) where rows holds the scores of each photo.
    """
    results_dir, reference_dir = Path(results_dir), Path(reference_dir)
    results = {_key(p, results_dir): p for p in list_images(results_dir)}
    references = {_key(p, reference_dir): p for p in list_images(reference_dir)}
    names = sorted(set(results) & set(references))
    if limit:
        names = names[:limit]
    if not names:
        raise SystemExit("No photos with the same file name were found in both folders.")

    rows = []
    for name in names:
        result = np.asarray(Image.open(results[name]).convert("RGB"))
        reference = Image.open(references[name]).convert("RGB")
        reference = _fit_reference(reference, result)

        psnr = peak_signal_noise_ratio(reference, result, data_range=255)
        ssim = structural_similarity(reference, result, channel_axis=2, data_range=255)
        mae = float(np.abs(reference.astype(np.float64) - result.astype(np.float64)).mean())
        rows.append((name, psnr, ssim, mae))

    summary = {
        "photos": len(rows),
        "psnr": float(np.mean([r[1] for r in rows])),
        "ssim": float(np.mean([r[2] for r in rows])),
        "mae": float(np.mean([r[3] for r in rows])),
    }
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="folder of brightened photos")
    parser.add_argument("--reference", required=True, help="folder of bright reference photos")
    parser.add_argument("--csv", default="", help="optional file to save the score of every photo")
    parser.add_argument("--limit", type=int, default=0, help="only the first N photos (0 = all)")
    args = parser.parse_args()

    summary, rows = evaluate_folders(args.results, args.reference, limit=args.limit)
    print(f"Photos scored: {summary['photos']}")
    print(f"PSNR (peak signal-to-noise ratio, dB, higher is better): {summary['psnr']:.2f}")
    print(f"SSIM (structural similarity, 0 to 1, higher is better): {summary['ssim']:.3f}")
    print(f"MAE  (mean absolute error, lower is better):            {summary['mae']:.2f}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["photo", "psnr", "ssim", "mae"])
            writer.writerows(rows)
        print(f"Saved the score of every photo to {args.csv}")