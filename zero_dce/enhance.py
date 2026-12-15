"""Brighten a folder of dark photos with a trained network."""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from dataset import list_images, load_rgb, to_tensor
from model import DCENet, get_device


def load_model(weights_path, device):
    checkpoint = torch.load(weights_path, map_location=device)
    model = DCENet(checkpoint["iterations"], checkpoint.get("channels", 32)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def enhance_folder(model, input_dir, output_dir, device, max_side=1200, limit=None):
    """Brighten every photo in input_dir and save it to output_dir as a PNG.

    Photos whose longest side is bigger than max_side are shrunk first (0 = never shrink).
    Returns the average seconds the network took per photo.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    paths = list_images(input_dir)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise SystemExit(f"No images found in {input_dir}")

    total_seconds = 0.0
    for path in paths:
        x = to_tensor(load_rgb(path, max_side=max_side)).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        enhanced, _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_seconds += time.perf_counter() - start

        array = (enhanced[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        out_path = output_dir / path.relative_to(input_dir).with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(out_path)

    return total_seconds / len(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="folder of dark photos")
    parser.add_argument("--output", required=True, help="folder for the brightened photos")
    parser.add_argument("--weights", default="checkpoints/zero_dce.pth", help="trained network file")
    parser.add_argument("--max_side", type=int, default=1200,
                        help="shrink photos whose longest side is bigger than this (0 = never)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N photos (0 = all)")
    args = parser.parse_args()

    device = get_device()
    model = load_model(args.weights, device)
    seconds = enhance_folder(model, args.input, args.output, device,
                             max_side=args.max_side, limit=args.limit)
    print(f"Saved the brightened photos to {args.output}")
    print(f"Average network time per photo: {seconds * 1000:.1f} ms on {device}")