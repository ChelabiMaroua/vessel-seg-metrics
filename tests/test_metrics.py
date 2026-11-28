import math

import nibabel as nib
import numpy as np
import pytest

from segmetrics import dice, iou, hd95, assd, cldice, betti0_error, evaluate
from segmetrics.cli import main as cli_main


def square(size=20, a=5, b=15):
    m = np.zeros((size, size), bool); m[a:b, a:b] = True; return m


def test_identical_masks_are_perfect():
    m = square()
    r = evaluate(m, m)
    assert r["dice"] == r["iou"] == r["cldice"] == 1.0
    assert r["hd95"] == r["assd"] == 0.0


def test_dice_iou_relation():
    a, b = square(a=5, b=15), square(a=8, b=18)
    d, j = dice(a, b), iou(a, b)
    assert math.isclose(d, 2 * j / (1 + j))


def test_empty_cases():
    z = np.zeros((5, 5), bool)
    assert dice(z, z) == 1.0 and hd95(z, z) == 0.0
    assert hd95(square(5, 1, 3), z) == float("inf")
    assert cldice(square(5, 1, 3), z) == 0.0


def test_hd95_uses_spacing():
    a, b = square(a=5, b=15), square(a=7, b=17)
    assert hd95(a, b, spacing=(2.0, 2.0)) == pytest.approx(2 * hd95(a, b))


def test_cldice_lower_than_dice_on_a_cut_bar():
    gt = np.zeros((64, 64), bool); gt[30:34, 2:62] = True
    broken = gt.copy(); broken[:, 30:34] = False
    assert dice(broken, gt) > 0.9
    assert cldice(broken, gt) < dice(broken, gt)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        dice(np.zeros((3, 3)), np.zeros((4, 4)))


def test_cldice_ignores_thickness():
    gt = np.zeros((64, 64), bool); gt[31:33, 2:62] = True
    thick = np.zeros_like(gt); thick[26:38, 2:62] = True
    assert cldice(thick, gt) == 1.0
    assert dice(thick, gt) < 0.5


def test_3d_and_cli(tmp_path, capsys):
    gt = np.zeros((16, 16, 16), np.uint8); gt[4:12, 4:12, 4:12] = 1
    pred = np.roll(gt, 1, axis=0)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    nib.save(nib.Nifti1Image(pred, aff), tmp_path / "p.nii.gz")
    nib.save(nib.Nifti1Image(gt, aff), tmp_path / "g.nii.gz")
    cli_main([str(tmp_path / "p.nii.gz"), str(tmp_path / "g.nii.gz")])
    out = capsys.readouterr().out
    assert '"dice": 0.875' in out
    assert assd(pred, gt, (0.5, 0.5, 0.5)) > 0


def test_betti0_counts_breaks():
    gt = np.zeros((32, 32), bool); gt[15:17, 2:30] = True
    broken = gt.copy(); broken[:, 10:12] = False; broken[:, 20:22] = False
    assert betti0_error(broken, gt) == 2
    assert dice(broken, gt) > 0.8
