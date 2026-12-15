"""The four loss functions. None of them needs a reference photo."""
import torch
import torch.nn.functional as F

# How strongly each loss counts in the total.
DEFAULT_WEIGHTS = {"spatial": 1.0, "exposure": 10.0, "color": 5.0, "smoothness": 200.0}


def spatial_consistency_loss(original, enhanced):
    """Neighboring regions keep the same brightness differences as in the original photo."""
    o = F.avg_pool2d(original.mean(dim=1, keepdim=True), 4)
    e = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), 4)
    diff_h = (e[:, :, :, 1:] - e[:, :, :, :-1]) - (o[:, :, :, 1:] - o[:, :, :, :-1])
    diff_v = (e[:, :, 1:, :] - e[:, :, :-1, :]) - (o[:, :, 1:, :] - o[:, :, :-1, :])
    # Factor 2: each neighboring pair is seen from both sides (left and right, up and down).
    return 2 * (diff_h.pow(2).mean() + diff_v.pow(2).mean())


def exposure_loss(enhanced, patch_size=16, target=0.6):
    """The average brightness of each small patch is pulled toward the target level."""
    patch_mean = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), patch_size)
    return (patch_mean - target).pow(2).mean()


def color_constancy_loss(enhanced):
    """The average red, green and blue levels stay close to each other (no color tint)."""
    mean_r, mean_g, mean_b = enhanced.mean(dim=(2, 3)).unbind(dim=1)
    d_rg = (mean_r - mean_g).pow(2)
    d_rb = (mean_r - mean_b).pow(2)
    d_gb = (mean_b - mean_g).pow(2)
    return (d_rg.pow(2) + d_rb.pow(2) + d_gb.pow(2) + 1e-12).sqrt().mean()


def smoothness_loss(alphas):
    """Curve values change smoothly between neighboring pixels."""
    b, c, h, w = alphas.shape
    tv_h = (alphas[:, :, 1:, :] - alphas[:, :, :-1, :]).pow(2).sum()
    tv_w = (alphas[:, :, :, 1:] - alphas[:, :, :, :-1]).pow(2).sum()
    return 2 * (tv_h / ((h - 1) * w) + tv_w / (h * (w - 1))) / b


def total_loss(original, enhanced, alphas, weights=None):
    """Weighted sum of the four losses. Returns the total and each weighted part."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    parts = {
        "spatial": w["spatial"] * spatial_consistency_loss(original, enhanced),
        "exposure": w["exposure"] * exposure_loss(enhanced),
        "color": w["color"] * color_constancy_loss(enhanced),
        "smoothness": w["smoothness"] * smoothness_loss(alphas),
    }
    total = sum(parts.values())
    return total, {name: value.item() for name, value in parts.items()}
