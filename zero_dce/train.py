"""Train DCE-Net on dark photos (no reference photos needed)."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TrainDataset
from losses import DEFAULT_WEIGHTS, total_loss
from model import DCENet, get_device, init_weights


def train(dataset, out_path, epochs=200, batch_size=8, lr=1e-4, weight_decay=1e-4,
          grad_clip=0.1, iterations=8, channels=32, weights=None, seed=0):
    """Train a new network and save it to out_path. Returns the last epoch's average loss."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = get_device()
    model = DCENet(iterations, channels).to(device)
    model.apply(init_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Training on {device}: {len(dataset)} photos, {epochs} epochs, "
          f"{iterations} curve steps, {channels} kernels per layer, learning rate {lr}")

    avg_loss = float("nan")
    for epoch in range(1, epochs + 1):
        sums = {"total": 0.0, "spatial": 0.0, "exposure": 0.0, "color": 0.0, "smoothness": 0.0}
        batches = 0
        for batch in loader:
            batch = batch.to(device)
            enhanced, alphas = model(batch)
            loss, parts = total_loss(batch, enhanced, alphas, weights)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            sums["total"] += loss.item()
            for name, value in parts.items():
                sums[name] += value
            batches += 1

        avg = {name: value / batches for name, value in sums.items()}
        avg_loss = avg["total"]
        print(f"epoch {epoch}/{epochs}  loss {avg['total']:.4f}  "
              f"(spatial {avg['spatial']:.4f}, exposure {avg['exposure']:.4f}, "
              f"color {avg['color']:.4f}, smoothness {avg['smoothness']:.4f})")
        torch.save({"iterations": iterations, "channels": channels,
                    "state_dict": model.state_dict()}, out_path)

    print(f"Saved the trained network to {out_path}")
    return avg_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train", help="folder of training photos")
    parser.add_argument("--out", default="checkpoints/zero_dce.pth", help="where to save the network")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=8, help="times the curve is applied")
    parser.add_argument("--channels", type=int, default=32, help="kernels in each layer")
    parser.add_argument("--size", type=int, default=256, help="training photos are resized to size x size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--w_spatial", type=float, default=DEFAULT_WEIGHTS["spatial"])
    parser.add_argument("--w_exposure", type=float, default=DEFAULT_WEIGHTS["exposure"])
    parser.add_argument("--w_color", type=float, default=DEFAULT_WEIGHTS["color"])
    parser.add_argument("--w_smoothness", type=float, default=DEFAULT_WEIGHTS["smoothness"])
    args = parser.parse_args()

    weights = {"spatial": args.w_spatial, "exposure": args.w_exposure,
               "color": args.w_color, "smoothness": args.w_smoothness}
    dataset = TrainDataset(args.train, size=args.size)
    train(dataset, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          weight_decay=args.weight_decay, grad_clip=args.grad_clip,
          iterations=args.iterations, channels=args.channels, weights=weights, seed=args.seed)