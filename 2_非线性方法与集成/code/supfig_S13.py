"""S13（第 15 章）补充图。运行：python3 code/supfig_S13.py（任意目录均可，几秒）。
输出 figures/sup/S13-*.pdf/.png。数据由 code/S13_supfig_data.R 导出到 code/data/S13_*.csv（说明见该脚本开头）。"""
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

# ---------------- 1. 两层抽样（15.4.1 节） ----------------
show = pd.read_csv(DATA / "S13_twolevel_show.csv")
st = pd.read_csv(DATA / "S13_twolevel_stats.csv").set_index("m")
mu0 = st["mu0"].iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, m in zip(axes, [50, 5]):
    d = show[show.m == m]
    for k, g in d.groupby("set"):
        ax.plot(g.pred, np.full(len(g), k), "o", color=sp.SKY, ms=2.6, alpha=0.55, mec="none")
        ax.plot(g.forest.iloc[0], k, "D", color=sp.BLUE, ms=4.5)
    ax.axvline(mu0, color=sp.VERMILLION, lw=1.0, ls="--")
    ax.axvline(st.loc[m, "mean_forest"], color=sp.INK2, lw=0.8, ls=":")
    ax.set_xlim(-4.2, 3.8)
    ax.set_yticks(range(1, 13), [f"Z{k}" for k in range(1, 13)], fontsize=7)
    ax.set_xlabel("在 $x_0$ 处的预测值")
    lab = "bagging" if m == 50 else "随机森林"
    ax.set_title(f"$m$ = {m}（{lab}）")
    r = st.loc[m]
    ax.text(0.02, 0.015, f"训练集之内（浅点的散布）：{r['within']:.2f}\n训练集之间（菱形的散布）：{r['between']:.3f}\n"
            f"$\\rho(x_0)$ = {r['between']:.3f} / {r['total']:.2f} = {r['rho']:.3f}",
            transform=ax.transAxes, fontsize=6.8, color=sp.INK2, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
axes[0].set_ylabel("12 个训练集")
axes[1].plot([], [], "o", color=sp.SKY, ms=3, label="单棵树（每个训练集画 30 棵）")
axes[1].plot([], [], "D", color=sp.BLUE, ms=4, label="整片森林（500 棵树）")
axes[1].plot([], [], "--", color=sp.VERMILLION, lw=1, label="真值 $\\mu(x_0)$")
axes[1].plot([], [], ":", color=sp.INK2, lw=0.8, label="森林预测的平均")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
sp.save(fig, OUT / "S13-twolevel")

# ---------------- 2. 变量重要性（15.3.2 节） ----------------
imp = pd.read_csv(DATA / "S13_importance.csv")
s = imp.groupby("var").agg(gini=("gini", "mean"), gini_sd=("gini", "std"), perm=("perm", "mean"), perm_sd=("perm", "std"))
names = {"noise_cont": "噪声（连续）", "noise_bin": "噪声（二值）", "famhist": "famhist（二值）"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
order = s.sort_values("gini").index.tolist()
y = np.arange(len(order))
for ax, col, ttl in [(a1, "gini", "Gini 重要性"), (a2, "perm", "袋外置换重要性")]:
    cols = [sp.VERMILLION if v.startswith("noise") else (sp.ORANGE if v == "famhist" else sp.BLUE) for v in order]
    ax.barh(y, s.loc[order, col], xerr=s.loc[order, col + "_sd"], color=cols, height=0.65,
            error_kw=dict(ecolor=sp.INK2, lw=0.7, capsize=1.5))
    ax.axvline(0, color=sp.CONTEXT, lw=0.8)
    ax.set_title(ttl)
    ax.set_xlabel("重要性（最大者 = 100；30 次平均 ± 1 SD）")
a1.set_yticks(y, [names.get(v, v) for v in order], fontsize=7.5)
a2.set_xlim(-20, 110)
fig.tight_layout()
sp.save(fig, OUT / "S13-importance")

# ---------------- 3. 最小结点规模（15.3.4 节） ----------------
ns = pd.read_csv(DATA / "S13_nodesize.csv").groupby("nodesize").mean(numeric_only=True)
cal = pd.read_csv(DATA / "S13_nodesize_calib.csv")
fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(7.4, 2.6))
x = np.arange(len(ns))
c1.plot(x, ns.err, "o-", color=sp.BLUE, ms=3.5, lw=1.2, label="测试误分类率")
c1.plot(x, ns.train_err, "s--", color=sp.INK2, ms=3, lw=0.9, label="训练误分类率")
c1.axhline(0.210, color=sp.VERMILLION, lw=0.8, ls=":", label="贝叶斯错误率 0.210")
c1.set_xticks(x, ns.index.astype(int), fontsize=7)
c1.set_xlabel("最小结点规模")
c1.set_ylim(0, 0.3)
c1.set_title("(a) 误分类率")
c1.legend(fontsize=6.3, loc="lower right")
c2.plot(x, ns.pmse, "o-", color=sp.ORANGE, ms=3.5, lw=1.2)
c2.set_xticks(x, ns.index.astype(int), fontsize=7)
c2.set_xlabel("最小结点规模")
c2.set_ylim(0, 0.05)
c2.set_title("(b) 概率误差")
c2.set_ylabel("$\\hat p(x)$ 与真实 $p(x)$ 的均方差")
bins = np.linspace(0, 1, 11)
for n, col, mk in [(1, sp.BLUE, "o"), (20, sp.GREEN, "s")]:
    g = cal[cal.nodesize == n]
    b = np.digitize(g.phat, bins[1:-1])
    px = [np.average(g.phat[b == k], weights=g.w[b == k]) for k in range(10)]
    py = [np.average(g.ptrue[b == k], weights=g.w[b == k]) for k in range(10)]
    c3.plot(px, py, mk + "-", color=col, ms=3.2, lw=1.0, label=f"最小结点规模 {n}")
c3.plot([0, 1], [0, 1], color=sp.CONTEXT, lw=0.8, ls="--")
c3.set_xlim(0, 1)
c3.set_ylim(0, 1)
c3.set_xlabel("森林的投票比例 $\\hat p(x)$")
c3.set_ylabel("真实概率 $p(x)$")
c3.set_title("(c) 校准")
c3.legend(fontsize=6.3, loc="upper left")
fig.tight_layout()
sp.save(fig, OUT / "S13-nodesize")

# ---------------- 4. 自适应近邻（15.4.3 节） ----------------
an = pd.read_csv(DATA / "S13_adaptnn.csv")
tg = pd.read_csv(DATA / "S13_adaptnn_targets.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
for j, ax in enumerate(axes, start=1):
    w = an[f"w{j}"].to_numpy()
    for cls, col in [(0, sp.BLUE), (1, sp.ORANGE)]:
        d = an[an.y == cls]
        ax.plot(d.x1, d.x2, "o", ms=2.2, color=col, alpha=0.35, mec="none")
    pos = w > 0
    ax.scatter(an.x1[pos], an.x2[pos], s=900 * w[pos], facecolors="none", edgecolors=sp.INK, lw=0.6)
    k = an[an[f"knn{j}"] == 1]
    ax.plot(k.x1, k.x2, "x", color=sp.VERMILLION, ms=5, mew=1.2)
    ax.plot(tg.x1[j - 1], tg.x2[j - 1], "*", color=sp.VERMILLION, ms=10, mec="white", mew=0.5)
    neff = 1 / np.sum(w ** 2)
    ax.set_title(f"$x_0$ = ({tg.x1[j - 1]:.1f}, {tg.x2[j - 1]:.1f})：有效近邻约 {neff:.0f} 个", fontsize=7.6)
    ax.set_xlabel("$X_1$")
axes[0].set_ylabel("$X_2$")
axes[2].plot([], [], "o", mfc="none", mec=sp.INK, ms=6, label="森林的权重（圈的面积）")
axes[2].plot([], [], "x", color=sp.VERMILLION, ms=5, label="3 个最近邻")
axes[2].legend(fontsize=6.3, loc="lower right")
fig.tight_layout()
sp.save(fig, OUT / "S13-adaptnn")
print("done")
