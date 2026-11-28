"""Segmentation metrics for binary masks in 2D or 3D.

All functions take boolean-like numpy arrays of identical shape. Distances use
the voxel `spacing` (e.g. in mm), so results are physical for CT/MR volumes.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def _as_bool(a, b):
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def dice(pred, gt):
    """Dice similarity coefficient. Two empty masks give 1.0."""
    pred, gt = _as_bool(pred, gt)
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else float(2 * np.logical_and(pred, gt).sum() / denom)


def iou(pred, gt):
    """Intersection over union (Jaccard index). Two empty masks give 1.0."""
    pred, gt = _as_bool(pred, gt)
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, gt).sum() / union)


def _surface_distances(pred, gt, spacing):
    """Distances from each surface voxel of `pred` to the surface of `gt`, and back."""
    footprint = ndi.generate_binary_structure(pred.ndim, 1)
    surf_p = pred ^ ndi.binary_erosion(pred, footprint)
    surf_g = gt ^ ndi.binary_erosion(gt, footprint)
    dt_g = ndi.distance_transform_edt(~surf_g, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~surf_p, sampling=spacing)
    return dt_g[surf_p], dt_p[surf_g]


def hd95(pred, gt, spacing=None):
    """95th percentile symmetric Hausdorff distance (inf if one mask is empty)."""
    pred, gt = _as_bool(pred, gt)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")
    d_pg, d_gp = _surface_distances(pred, gt, spacing)
    return float(np.percentile(np.concatenate([d_pg, d_gp]), 95))


def assd(pred, gt, spacing=None):
    """Average symmetric surface distance (inf if one mask is empty)."""
    pred, gt = _as_bool(pred, gt)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")
    d_pg, d_gp = _surface_distances(pred, gt, spacing)
    return float(np.concatenate([d_pg, d_gp]).mean())


def cldice(pred, gt):
    """Centerline Dice (Shit et al., CVPR 2021).

    Harmonic mean of topology precision (fraction of the predicted skeleton
    inside the ground truth) and topology sensitivity (fraction of the ground
    truth skeleton inside the prediction). It ignores vessel thickness and
    focuses on whether the centerlines are right.
    """
    pred, gt = _as_bool(pred, gt)
    if not pred.any() and not gt.any():
        return 1.0
    if not pred.any() or not gt.any():
        return 0.0
    skel_p, skel_g = skeletonize(pred), skeletonize(gt)
    tprec = np.logical_and(skel_p, gt).sum() / max(skel_p.sum(), 1)
    tsens = np.logical_and(skel_g, pred).sum() / max(skel_g.sum(), 1)
    return 0.0 if tprec + tsens == 0 else float(2 * tprec * tsens / (tprec + tsens))


def betti0_error(pred, gt):
    """Absolute difference in the number of connected components (Betti-0).

    A vessel tree should be one connected object: every break adds a component,
    even when it costs almost nothing in Dice.
    """
    pred, gt = _as_bool(pred, gt)
    footprint = ndi.generate_binary_structure(pred.ndim, pred.ndim)
    return int(abs(ndi.label(pred, footprint)[1] - ndi.label(gt, footprint)[1]))


def evaluate(pred, gt, spacing=None):
    """Return all metrics as a dict."""
    return {
        "dice": dice(pred, gt),
        "iou": iou(pred, gt),
        "cldice": cldice(pred, gt),
        "hd95": hd95(pred, gt, spacing),
        "assd": assd(pred, gt, spacing),
        "betti0_error": betti0_error(pred, gt),
    }
