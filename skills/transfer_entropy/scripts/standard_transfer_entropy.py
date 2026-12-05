"""Standard one-step source-to-target transfer entropy."""
import numpy as np


def standard_transfer_entropy(source, target, *, lag=1, bins=10):
    """H(target current | target past) - H(target current | target past, source past)."""
    x = np.asarray(source, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) <= lag:
        raise ValueError("Returns must be aligned and long enough.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Returns must be finite.")
    if not isinstance(lag, int) or isinstance(lag, bool) or lag < 1 or bins != 10:
        raise ValueError("Expected a positive lag and 10 bins.")
    xb = np.digitize(x, bins=np.linspace(x.min(), x.max(), bins)) - 1
    yb = np.digitize(y, bins=np.linspace(y.min(), y.max(), bins)) - 1
    xp, yp, yf = xb[:-lag], yb[:-lag], yb[lag:]
    joint = np.histogramdd([yf, xp, yp], bins=bins)[0] + 1e-10
    joint /= joint.sum()
    target_current_past = joint.sum(axis=1)
    target_past = target_current_past.sum(axis=0)
    source_past_target_past = joint.sum(axis=0)
    h_without_source = -np.sum(target_current_past * np.log2(target_current_past / target_past[None, :]))
    h_with_source = -np.sum(joint * np.log2(joint / source_past_target_past[None, :, :]))
    return float(h_without_source - h_with_source)
