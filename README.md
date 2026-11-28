<div align="center">

# 🎀 vessel-seg-metrics

**Overlap, surface and topology metrics for vessel segmentation — Dice, IoU, HD95, ASSD, clDice and Betti-0 error, in 2D and 3D**

![Python](https://img.shields.io/badge/Python-3.9+-ff69b4?style=flat-square&logo=python&logoColor=white)
![NIfTI](https://img.shields.io/badge/NIfTI-nibabel-c471ed?style=flat-square)
![tests](https://img.shields.io/badge/tests-9%20passing-f7a1c4?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-b388eb?style=flat-square)

<img src="figures/why_cldice.png" width="100%"/>

</div>

## 🌸 Why

For cerebral arteries, **Dice alone is misleading**: a few broken pixels barely
change it but split the vascular tree, and a thick over-segmentation is
punished by Dice even though the topology is right. This small library puts
overlap, surface-distance and topology metrics side by side, with a CLI for
NIfTI masks (CTA, MRA).

## 📊 What the toy example shows

Produced by `python examples/why_cldice.py`:

| Case | Dice | clDice | HD95 (px) | Extra components |
|---|---|---|---|---|
| Ground truth | 1.000 | 1.000 | 0.00 | 0 |
| Broken vessels | 0.965 | 0.967 | 0.00 | 2 |
| Too thick | 0.496 | 1.000 | 3.00 | 0 |
| Branches fused | 0.426 | 0.682 | 14.04 | 0 |

- **Broken vessels**: Dice stays at 0.97 but the tree falls apart: only the connected-component count (Betti-0) sees it.
- **Too thick**: Dice drops to 0.50 while clDice stays at 1.0, because the centerlines are all correct.
- **Branches fused**: clDice drops because the skeleton of the blob runs outside the true vessels.

## 🧮 Metrics

| Function | What it measures |
|---|---|
| `dice`, `iou` | voxel overlap |
| `hd95`, `assd` | surface distances, in mm when `spacing` is given |
| `cldice` | centerline Dice ([Shit et al., CVPR 2021](https://arxiv.org/abs/2003.07311)) |
| `betti0_error` | difference in number of connected components |
| `evaluate` | all of the above as a dict |

## 💻 Usage

```bash
pip install -r requirements.txt
pytest -q

# compare two NIfTI masks (spacing read from the header)
python -m segmetrics.cli prediction.nii.gz ground_truth.nii.gz
python -m segmetrics.cli prediction.nii.gz ground_truth.nii.gz --label 3   # one class
```

```python
from segmetrics import evaluate
scores = evaluate(pred_mask, gt_mask, spacing=(0.5, 0.5, 0.5))
```

## 🔭 Next steps

- Betti-1 (loops) for the Circle of Willis
- Per-class report for multi-label vessel atlases (TopCoW / TopBrain labels)

---
<div align="center"><sub>Made with 💕 by <a href="https://github.com/ChelabiMaroua">Maroua Cerine Chelabi</a></sub></div>
