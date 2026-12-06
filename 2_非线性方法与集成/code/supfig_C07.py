"""C07（CASI 第 10–11 章配套译读）补充图。先运行 code/C07_sim.py 生成 code/data/C07_*.csv。
运行：taskpolicy -b python3 code/supfig_C07.py（几秒）。输出 figures/sup/C07-*.pdf/.png。
  C07-se        第 10 章末：(a) 刀切法与自助法标准误——均值对中位数；(b) 自助法标准误随 B 的蒙特卡罗波动；
                (c) 重复测量数据按行重抽与按患者重抽
  C07-coverage  第 11 章末：(a)(b) 偏态总体均值的 95% 区间两侧的漏覆盖率随 n 的变化；(c) n = 22 的相关系数
"""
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
DATA = HERE / "code" / "data"
B, V, G, O, P, S = sp.CATEGORICAL   # 蓝、朱红、绿、橙、紫、天蓝
COL = {"标准": sp.CONTEXT, "百分位数": S, "BC": G, "BCa": V, "自助法 t": B, "t 区间": O, "Fisher z": P}


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold")


def fig_se():
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0], wspace=0.42))
    # (a)
    d = pd.read_csv(DATA / "C07_se_median.csv")
    pos, data, cols, labs = [], [], [], []
    k = 0
    for stat in ("均值", "中位数"):
        for meth, c in (("刀切法", O), ("自助法", B)):
            for j, n in enumerate((25, 101)):
                data.append(d.query("stat == @stat and method == @meth and n == @n").ratio.to_numpy())
                pos.append(k + 0.38 * j)
                cols.append(c)
            labs.append((k + 0.19, "%s\n%s" % (stat, meth)))
            k += 1.1
        k += 0.35
    bp = ax[0].boxplot(data, positions=pos, widths=0.3, whis=(10, 90), showfliers=False, patch_artist=True,
                       medianprops=dict(color=sp.INK, lw=1.0))
    for i, (box, c) in enumerate(zip(bp["boxes"], cols)):
        box.set(facecolor=c, alpha=0.35 if i % 2 == 0 else 0.75, edgecolor=c)
    ax[0].axhline(1, color=sp.CONTEXT, ls=":", lw=0.9)
    ax[0].set_xticks([p for p, _ in labs], [s for _, s in labs], fontsize=7)
    ax[0].set(ylabel="估计的标准误 / 真实标准差", ylim=(0, 2.25))
    ax[0].text(0.02, 0.97, "每对箱子：浅色 n = 25，深色 n = 101\n箱子 25%–75%，须 10%–90%", transform=ax[0].transAxes,
               fontsize=6.3, va="top", color=sp.INK2)
    tag(ax[0], "(a) 偏态数据，刀切法 vs 自助法")
    # (b)
    e = pd.read_csv(DATA / "C07_se_B.csv")
    ref = pd.read_csv(DATA / "C07_se_B_ref.csv").iloc[0]
    Bs = sorted(e.B.unique())
    xs = np.arange(len(Bs))
    ax[1].axhspan(ref.ideal - ref.jab, ref.ideal + ref.jab, color=sp.GRID, zorder=0)
    ax[1].axhline(ref.ideal, color=sp.CONTEXT, ls=":", lw=0.9)
    rng = np.random.default_rng(0)
    for i, b in enumerate(Bs):
        v = e.query("B == @b").se.to_numpy()
        ax[1].scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=B, alpha=0.6, lw=0)
    ax[1].set_xticks(xs, [str(b) for b in Bs], fontsize=7)
    ax[1].set(xlabel="自助重复次数 $B$", ylabel=r"$\widehat{\mathrm{se}}_{\mathrm{boot}}$（特征值比）", ylim=(0.045, 0.108))
    ax[1].text(len(Bs) - 1, ref.ideal + ref.jab + 0.002, "自助后刀切法：$\\pm %.3f$" % ref.jab, fontsize=6.5, ha="right",
               va="bottom", color=sp.INK2)
    tag(ax[1], "(b) 学生成绩数据，40 组种子")
    # (c)
    c = pd.read_csv(DATA / "C07_cluster.csv")
    for meth, col, mk in (("按行重抽", O, "o"), ("按病人重抽", B, "s")):
        q = c.query("method == @meth")
        ax[2].plot(q.icc, q.coverage, color=col, marker=mk, ms=3.5, lw=1.4, label=meth.replace("病人", "患者"))
    ax[2].axhline(0.95, color=sp.CONTEXT, ls=":", lw=0.9)
    ax[2].set(xlabel="组内相关系数", ylabel="95% 百分位数区间的实际覆盖率", ylim=(0.55, 1.0), xticks=[0, 0.3, 0.5, 0.7])
    ax[2].legend(fontsize=6.8, loc="lower left")
    tag(ax[2], "(c) 30 名患者，各测 6 次")
    sp.save(fig, OUT / "C07-se")


def fig_cov():
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.38))
    d = pd.read_csv(DATA / "C07_cover_lnorm.csv")
    order = ["标准", "t 区间", "百分位数", "BC", "BCa", "自助法 t"]
    for k, (col, ttl) in enumerate((("miss_high", "(a) 真值在上限之上"), ("miss_low", "(b) 真值在下限之下"))):
        for m in order:
            q = d.query("method == @m").sort_values("n")
            ax[k].plot(q.n, q[col], color=COL[m], marker="o", ms=3, lw=1.4 if m in ("BCa", "自助法 t") else 1.0,
                       ls="--" if m == "t 区间" else "-", label=m)
        ax[k].axhline(0.025, color=sp.INK, ls=":", lw=0.9)
        ax[k].set_xscale("log")
        ax[k].set_xticks([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"])
        ax[k].minorticks_off()
        ax[k].set(xlabel="样本量 $n$", ylim=(0, 0.22) if k == 0 else (0, 0.06))
        tag(ax[k], ttl)
    ax[0].set_ylabel("漏覆盖率（名义 0.025）")
    ax[0].legend(fontsize=6.5, loc="upper right", ncol=1, handlelength=2.2)
    # (c)
    c = pd.read_csv(DATA / "C07_cover_corr.csv")
    meths = ["标准", "百分位数", "BC", "BCa", "自助法 t", "Fisher z"]
    y = np.arange(len(meths))[::-1]
    for yi, m in zip(y, meths):
        r = c.query("method == @m").iloc[0]
        ax[2].barh(yi, -r.miss_low, color=COL[m], alpha=0.55, height=0.62)
        ax[2].barh(yi, r.miss_high, color=COL[m], height=0.62)
        ax[2].text(r.miss_high + 0.003, yi, "%.1f%%" % (100 * (r.miss_low + r.miss_high)), va="center", fontsize=6.5,
                   color=sp.INK2)
    for xv in (-0.025, 0.025):
        ax[2].axvline(xv, color=sp.INK, ls=":", lw=0.9)
    ax[2].axvline(0, color=sp.INK, lw=0.6)
    ax[2].set_yticks(y, meths, fontsize=7)
    ax[2].set_xticks([-0.06, -0.04, -0.02, 0, 0.02, 0.04], ["0.06", "0.04", "0.02", "0", "0.02", "0.04"])
    ax[2].set(xlim=(-0.075, 0.07))
    ax[2].set_xlabel("左：真值在下限之下；右：真值在上限之上", fontsize=7.5)
    tag(ax[2], "(c) 相关系数，$\\rho = 0.5$，$n = 22$")
    sp.save(fig, OUT / "C07-coverage")


if __name__ == "__main__":
    fig_se()
    fig_cov()
