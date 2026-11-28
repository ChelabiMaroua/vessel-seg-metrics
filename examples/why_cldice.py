"""Compare overlap and topology metrics on a toy vessel: small breaks barely
change Dice but split the tree, and a thick mask has a low Dice but a correct
centerline.

Run: python examples/why_cldice.py
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from segmetrics import evaluate  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)


def vessel_y(size=128, hw=1):
    m = np.zeros((size, size), bool)
    yy, xx = np.ogrid[:size, :size]
    m |= (np.abs(xx - 64) <= hw) & (yy >= 64)                    # trunk
    for s in (-1, 1):                                             # two branches
        m |= (np.abs((xx - 64) - s * (64 - yy)) <= hw) & (yy < 64) & (yy > 10)
    return m


gt = vessel_y()
yy, xx = np.ogrid[:128, :128]
gap = gt.copy()                                                   # three short breaks
gap[90:96, :] = False; gap[40:45, :40] = False; gap[30:35, 80:] = False
thick = ndi.binary_dilation(gt, iterations=3)                     # over-segmentation
merged = gt | ((yy < 64) & (yy > 25) & (np.abs(xx - 64) < (64 - yy)))   # space between branches filled

cases = {"Ground truth": gt, "Broken vessels": gap, "Too thick": thick, "Branches fused": merged}
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
print("| Case | Dice | clDice | HD95 (px) | Extra components |")
print("|---|---|---|---|---|")
for ax, (name, m) in zip(axes, cases.items()):
    r = evaluate(m, gt)
    ax.imshow(m, cmap=ListedColormap(["#fff0f6", "#d63384"])); ax.axis("off")
    ax.set_title(f"{name}\nDice {r['dice']:.2f} · clDice {r['cldice']:.2f} · +{r['betti0_error']} comp.")
    print(f"| {name} | {r['dice']:.3f} | {r['cldice']:.3f} | {r['hd95']:.2f} | {r['betti0_error']} |")
fig.suptitle("Overlap vs topology on a toy vessel", color="#d63384", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "why_cldice.png", dpi=120)
