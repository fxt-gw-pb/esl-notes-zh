"""第 1 章补充图。先在 code/ 下运行 Rscript ch1_spam.R 生成 code/data/ch1_spam_george_you.csv。
运行：python3 code/supfig_ch1.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
d = pd.read_csv(HERE / "code" / "data" / "ch1_spam_george_you.csv")
rng = np.random.default_rng(1)
sub = d.sample(900, random_state=1)
jit = lambda v: v + rng.uniform(-0.03, 0.03, len(v))   # 只为看清堆在 0 上的点

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
g = np.linspace(0, 2.2, 200)
for ax, title in zip(axes, ["（a）规则一：两个阈值", "（b）规则二：一条斜线"]):
    for cls, c, lab in [("email", sp.BLUE, "email"), ("spam", sp.VERMILLION, "spam")]:
        s = sub[sub.spam == cls]
        ax.scatter(jit(s.george.to_numpy()), jit(s.you.to_numpy()), s=5, color=c, alpha=0.35, lw=0, label=lab)
    ax.set_xlim(-0.08, 2.2); ax.set_ylim(-0.1, 4.0)
    ax.set_xlabel("%george"); ax.set_title(title, fontweight="normal")
axes[0].set_ylabel("%you")
a = axes[0]
a.fill_between([-0.08, 0.6], 1.5, 4.0, color=sp.VERMILLION, alpha=0.10, lw=0)
a.plot([0.6, 0.6], [1.5, 4.0], color=sp.INK, lw=1); a.plot([-0.08, 0.6], [1.5, 1.5], color=sp.INK, lw=1)
a.text(0.05, 3.7, "判为 spam", fontsize=7.5)
b = axes[1]
b.fill_between(g, 1.5 * g, 4.0, color=sp.VERMILLION, alpha=0.10, lw=0)
b.plot(g, 1.5 * g, color=sp.INK, lw=1)
b.text(0.05, 3.7, "判为 spam", fontsize=7.5)
b.text(1.02, 0.72, "%you = 1.5·%george", fontsize=7)
for ax in axes:   # 表 1.1 的两类均值
    ax.plot(1.27, 1.27, "D", color=sp.BLUE, mec=sp.INK, mew=0.6, ms=6)
    ax.plot(0.00, 2.26, "D", color=sp.VERMILLION, mec=sp.INK, mew=0.6, ms=6)
axes[0].plot([], [], "D", color=sp.LIGHT, mec=sp.INK, mew=0.6, ms=5, label="表 1.1 的类均值")
axes[0].legend(loc="upper right", fontsize=7, markerscale=1.5)
sp.save(fig, OUT / "ch1-spam-rules")
print("done")
