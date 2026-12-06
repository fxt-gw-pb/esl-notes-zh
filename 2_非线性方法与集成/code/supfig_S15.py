"""S15（第 10 章 10.10–10.14）补充图。运行：python3 code/supfig_S15.py [图名 ...]（任意目录均可，约 10 秒）。
输出 figures/sup/S15-*.pdf/.png。
  S15-onestep   10.10 节：算法 10.3 的一轮拆开看（一维模拟数据加离群值；平方、Huber、绝对损失），在本脚本里现算
  S15-interact  10.11 节：真实模型的交互作用阶数与树的规模 J        数据 code/data/S15_interact.csv
  S15-shrink    10.12 节：南非心脏病数据上收缩 nu 与迭代次数 M      数据 code/data/S15_shrink.csv
  S15-rcs       10.14.1 节：树桩 boosting 的偏依赖与限制性立方样条  数据 code/data/S15_rcs*.csv
后三张的数据由 code/S15_supfig_data.R 生成（说明见该脚本开头）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
LOSSCOL = {"L2": sp.BLUE, "Huber": sp.GREEN, "L1": sp.ORANGE}
LOSSLAB = {"L2": "平方误差", "Huber": "Huber（$\\alpha$ = 0.9）", "L1": "绝对误差"}


# ---------------------------------------------------------------- S15-onestep
def boost(x, y, loss, M=200, nu=0.1, J=4, grid=None):
    """算法 10.3（加收缩 10.41）。返回网格上的 f_M，以及第 1 轮的残差、伪残差、终端区域、2(b) 与 2(c) 的叶子值。"""
    X, G = x[:, None], grid[:, None]
    f = np.full(len(y), np.mean(y) if loss == "L2" else np.median(y))      # 第 1 行：最优常数
    fg = np.full(len(grid), f[0])
    first = None
    for m in range(M):
        r = y - f
        if loss == "L2":
            g = r
        elif loss == "L1":
            g = np.sign(r)
        else:
            delta = np.quantile(np.abs(r), 0.9)
            g = np.where(np.abs(r) <= delta, r, delta * np.sign(r))
        tree = DecisionTreeRegressor(max_leaf_nodes=J, min_samples_leaf=5).fit(X, g)   # 2(b)：对伪残差拟合回归树
        leaf = tree.apply(X)
        gam = {}
        for j in np.unique(leaf):                                                     # 2(c)：按原损失求各区域的常数
            rj = r[leaf == j]
            if loss == "L2":
                gam[j] = rj.mean()
            elif loss == "L1":
                gam[j] = np.median(rj)
            else:                                    # Friedman（2001）的一步近似：中位数加截断后的平均偏离
                med = np.median(rj)
                gam[j] = med + np.mean(np.sign(rj - med) * np.minimum(delta, np.abs(rj - med)))
        if m == 0:
            first = dict(r=r, g=g, leaf=leaf, gam=gam, bmean={j: g[leaf == j].mean() for j in gam})
        f = f + nu * np.array([gam[j] for j in leaf])                                # 2(d)
        fg = fg + nu * np.array([gam[j] for j in tree.apply(G)])
    return fg, first


def onestep():
    rng = np.random.default_rng(15)
    n = 150
    x = np.sort(rng.uniform(0, 1, n))
    y = 3 * np.sin(2 * np.pi * x) + rng.normal(0, 0.9, n)
    out = np.where((x > 0.55) & (x < 0.95))[0][2::7][:8]          # 8 个离群值，分散在 sin 的谷底一带，向上偏 10
    y[out] += 10
    grid = np.linspace(0, 1, 400)
    fits = {L: boost(x, y, L, grid=grid) for L in ["L2", "Huber", "L1"]}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    a = axes[0]
    isout = np.zeros(n, bool)
    isout[out] = True
    a.plot(x[~isout], y[~isout], "o", ms=2.3, color=sp.CONTEXT, mec="none")
    a.plot(x[isout], y[isout], "^", ms=3.5, color=sp.VERMILLION, mec="none", label="离群值（8 个）")
    a.plot(grid, 3 * np.sin(2 * np.pi * grid), color=sp.INK, lw=0.9, ls="--", label="真实函数")
    for L in ["L2", "Huber", "L1"]:
        a.plot(grid, fits[L][0], color=LOSSCOL[L], lw=1.3, label=LOSSLAB[L])
    a.set_ylim(-6, 14)
    a.set_xlabel("$x$")
    a.set_ylabel("$y$")
    a.set_title("(a) 200 轮之后（$J$ = 4，$\\nu$ = 0.1）", fontsize=8)
    a.legend(fontsize=6, loc="upper left", ncol=1)
    for ax, L, ttl in [(axes[1], "L2", "(b) 平方误差：第 1 轮（2(b) 与 2(c) 重合）"), (axes[2], "L1", "(c) 绝对误差：第 1 轮")]:
        d = fits[L][1]
        ax.plot(x, d["r"], "o", ms=2.2, color=sp.LIGHT, mec="none", label="残差 $y_i - f_0(x_i)$")
        if L == "L1":
            ax.plot(x, d["g"], "o", ms=2.0, color=LOSSCOL[L], alpha=0.5, mec="none", label="伪残差 sign(残差)")
        for k, j in enumerate(sorted(d["gam"], key=lambda j: x[d["leaf"] == j].min())):
            xs = x[d["leaf"] == j]
            lo, hi = xs.min(), xs.max()
            ax.hlines(d["bmean"][j], lo, hi, color=sp.INK, lw=1.1, ls=(0, (2, 1.5)),
                      label="2(b) 树的叶子均值" if k == 0 else None)
            ax.hlines(d["gam"][j], lo, hi, color=LOSSCOL[L], lw=2.0,
                      label="2(c) 重新求的常数 $\\gamma_{j1}$" if k == 0 else None)
            if k > 0:
                ax.axvline(lo, color=sp.CONTEXT, lw=0.5, ls="-")
        ax.set_ylim(-6.5, 14)
        ax.set_xlabel("$x$")
        ax.set_title(ttl, fontsize=8)
        ax.legend(fontsize=6, loc="upper left")
    axes[1].set_ylabel("残差尺度")
    fig.tight_layout()
    sp.save(fig, OUT / "S15-onestep")
    for L in ["L2", "Huber", "L1"]:
        d = fits[L][1]
        cuts = sorted(x[d["leaf"] == j].min() for j in d["gam"])[1:]
        mse = np.mean((fits[L][0] - 3 * np.sin(2 * np.pi * grid)) ** 2)
        print(f"S15-onestep {L}: 第 1 轮切分点 {np.round(cuts, 3)}；2(b) 叶子值 "
              f"{np.round(sorted(d['bmean'].values()), 2)}；2(c) {np.round(sorted(d['gam'].values()), 2)}；"
              f"200 轮后与真实函数的均方差 {mse:.3f}")


# ---------------------------------------------------------------- S15-interact
def interact():
    d = pd.read_csv(DATA / "S15_interact.csv")
    d = d[d.scen != "D"]                      # D（纯三阶交互）所有 J 都学不到，只在正文里提
    tre = d[d.J != "GAM"].copy()
    tre["J"] = tre.J.astype(int)
    gam = d[d.J == "GAM"].groupby("scen").excess.mean()
    s = tre.groupby(["scen", "J"]).agg(ex=("excess", "mean"), lo=("excess", "min"), hi=("excess", "max"),
                                       M=("M", "mean")).reset_index()
    lab = {"A": "A 纯加性", "B": "B 二阶交互", "C": "C 主效应 + 三阶交互"}
    col = {"A": sp.BLUE, "B": sp.ORANGE, "C": sp.GREEN}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for sc in ["A", "B", "C"]:
        g = s[s.scen == sc]
        a1.errorbar(g.J, g.ex, yerr=[g.ex - g.lo, g.hi - g.ex], fmt="o-", color=col[sc], ms=3.5, lw=1.2,
                    capsize=2, elinewidth=0.7, label=lab[sc])
        a1.axhline(gam[sc], color=col[sc], lw=0.9, ls="--")
        a2.plot(g.J, g.M, "o-", color=col[sc], ms=3.5, lw=1.2, label=lab[sc])
    a1.axvspan(4, 8, color=sp.GRID, zorder=0)
    a1.text(5.6, 0.36, "$4 \\leq J \\leq 8$", ha="center", va="top", fontsize=7, color=sp.INK2)
    a1.plot([], [], color=sp.INK2, ls="--", lw=0.9, label="加性 GAM（同色虚线）")
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xticks([2, 3, 4, 6, 10, 20], ["2", "3", "4", "6", "10", "20"])
        ax.minorticks_off()
        ax.set_xlabel("每棵树的终端结点数 $J$")
    a1.set_ylabel("超额测试偏差（0 = 真实模型）")
    a1.set_title("(a) 各取验证集上最好的 $M$", fontsize=8)
    a1.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1, 0.9))
    b2 = s[(s.scen == "B") & (s.J == 2)]
    a2.annotate("B 用树桩什么也学不到，\n第 10 棵就停", (2, float(b2.M.iloc[0])), textcoords="offset points",
                xytext=(8, 4), fontsize=6.5, color=col["B"])
    a2.set_yscale("log")
    a2.set_ylabel("验证集选出的迭代次数 $M$")
    a2.set_title("(b) 树越大，需要的树越少", fontsize=8)
    fig.tight_layout()
    sp.save(fig, OUT / "S15-interact")
    print("S15-interact：\n", s.round(3).to_string(index=False), "\nGAM:", gam.round(3).to_dict())


# ---------------------------------------------------------------- S15-shrink
def shrink():
    d = pd.read_csv(DATA / "S15_shrink.csv")
    col = {1.0: sp.VERMILLION, 0.1: sp.BLUE, 0.01: sp.GREEN}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for nu in [1.0, 0.1, 0.01]:
        g = d[np.isclose(d.nu, nu)].sort_values("M")
        i = g.dev.idxmin()
        a1.plot(g.M, g.dev, color=col[nu], lw=1.3, label=f"$\\nu$ = {nu:g}")
        a1.plot(g.M[i], g.dev[i], "o", color=col[nu], ms=4)
        a1.annotate(f"$M^*$ = {int(g.M[i])}", (g.M[i], g.dev[i]), textcoords="offset points", xytext=(0, -10),
                    ha="center", fontsize=6.5, color=col[nu])
        a2.plot(g.M, g.auc, color=col[nu], lw=1.3, label=f"$\\nu$ = {nu:g}")
        a2.plot(g.M[i], g.auc[i], "o", color=col[nu], ms=4)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlabel("迭代次数 $M$（树桩的棵数，对数刻度）")
    a1.set_ylabel("交叉验证的平均偏差")
    a1.set_ylim(1.05, 1.5)
    a1.text(11, 1.485, "$\\nu$ = 1 时继续上升，\n$M$ = 5000 时为 6.06", fontsize=6.5, color=col[1.0], ha="left", va="top")
    a1.set_title("(a) 偏差：$\\nu$ = 0.1 与 0.01 的谷底一样低，位置差 10 倍", fontsize=8)
    a1.legend(fontsize=6.5, loc="upper left")
    a2.set_ylabel("交叉验证的 AUC")
    a2.set_title("(b) AUC：最好的 $M$ 与偏差的几乎相同", fontsize=8)
    fig.tight_layout()
    sp.save(fig, OUT / "S15-shrink")


# ---------------------------------------------------------------- S15-rcs
def rcs():
    d = pd.read_csv(DATA / "S15_rcs.csv")
    kn = pd.read_csv(DATA / "S15_rcs_knots.csv")
    ms = sorted({m for m in d.model.unique() if m.startswith("M")}, key=lambda m: int(m[1:]))
    cols = dict(zip(ms, [sp.LIGHT, sp.SKY, sp.BLUE]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, v, xl in [(axes[0], "age", "age（岁）"), (axes[1], "tobacco", "tobacco（累计吸烟量，kg）")]:
        for m in ms:
            g = d[(d["var"] == v) & (d.model == m)]
            lab = f"树桩 boosting，$M$ = {m[1:]}" + ("（交叉验证选的）" if m == ms[-1] else "")
            ax.step(g.x, g.y, where="post", color=cols[m], lw=1.3 if m == ms[-1] else 1.0, label=lab)
        g = d[(d["var"] == v) & (d.model == "RCS")]
        ax.plot(g.x, g.y, color=sp.ORANGE, lw=1.4, label="logistic 回归，4 结点限制性立方样条")
        for k in kn[kn["var"] == v].knot:
            ax.axvline(k, color=sp.ORANGE, lw=0.5, ls=":")
        ax.set_xlabel(xl)
        ax.axhline(0, color=sp.GRID, lw=0.6, zorder=0)
    axes[0].set_ylabel("对 chd 对数比值的作用（减去样本均值）")
    axes[0].legend(fontsize=6.2, loc="upper left")
    axes[0].set_title("(a) age", fontsize=8)
    axes[1].set_title("(b) tobacco：右尾数据稀少", fontsize=8)
    fig.tight_layout()
    sp.save(fig, OUT / "S15-rcs")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["onestep", "interact", "shrink", "rcs"]
    for name in todo:
        globals()[name]()
    print("done")
