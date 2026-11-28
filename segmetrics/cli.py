"""Command line: compare two NIfTI masks.

    python -m segmetrics.cli prediction.nii.gz ground_truth.nii.gz [--label 3]
"""
import argparse
import json

import nibabel as nib
import numpy as np

from .metrics import evaluate


def main(argv=None):
    p = argparse.ArgumentParser(description="Segmentation metrics for NIfTI masks")
    p.add_argument("prediction")
    p.add_argument("ground_truth")
    p.add_argument("--label", type=int, default=None,
                   help="evaluate one label of a multi-class mask (default: foreground > 0)")
    args = p.parse_args(argv)
    pred_img, gt_img = nib.load(args.prediction), nib.load(args.ground_truth)
    pred, gt = np.asanyarray(pred_img.dataobj), np.asanyarray(gt_img.dataobj)
    if args.label is None:
        pred, gt = pred > 0, gt > 0
    else:
        pred, gt = pred == args.label, gt == args.label
    spacing = tuple(float(s) for s in gt_img.header.get_zooms()[: gt.ndim])
    print(json.dumps(evaluate(pred, gt, spacing), indent=2))


if __name__ == "__main__":
    main()
