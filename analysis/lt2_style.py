"""Figures of lightning talk 2 in the font of the slides: Latin Modern Sans, which the
metropolis theme falls back to when Fira Sans is not installed (the case here)."""
import subprocess

import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf"):
    path = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
    if path:
        font_manager.fontManager.addfont(path)
FAMILY = font_manager.FontProperties(fname=path).get_name() if path else "sans-serif"


def apply(size):
    plt.rcParams.update({"font.family": FAMILY, "font.size": size, "mathtext.fontset": "custom",
                         "mathtext.rm": FAMILY, "mathtext.it": f"{FAMILY}:italic",
                         "mathtext.bf": f"{FAMILY}:bold", "pdf.fonttype": 3})
