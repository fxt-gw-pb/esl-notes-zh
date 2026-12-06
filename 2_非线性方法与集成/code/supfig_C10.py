"""C10（卷二末专题，Molnar 选节）补充图。先运行 code/C10_sim.py 生成 code/data/C10_*.csv。
运行：taskpolicy -b python3 code/supfig_C10.py（几秒）。输出 figures/sup/C10-*.pdf/.png。
  C10-pdp  第一部分末：(a) 正负效应抵消；(b) 特征相关时的偏依赖；(c) logistic 模型的 c-ICE（概率尺度）
  C10-imp  第三部分末：(a) 随机森林置换重要性被相关副本分摊；(b) 三种价值函数的 Shapley 值；(c) 过拟合模型的测试集 PFI 与 SHAP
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


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold")


def fig_pdp():
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.65), gridspec_kw=dict(wspace=0.38))
    # (a)
    d = pd.read_csv(DATA / "C10_pdp_cancel.csv")
    for (i, g), q in d[d.id >= 0].groupby(["id", "group"]):
        ax[0].plot(q.x, q.pred, color=(O if g == 0 else B), lw=0.6, alpha=0.45)
    q = d[d.id == -1]
    ax[0].plot(q.x, q.pred, color=sp.INK, lw=2.0, label="偏依赖（平均）")
    ax[0].plot([], [], color=O, lw=1, label="ICE：$x_2 = 0$")
    ax[0].plot([], [], color=B, lw=1, label="ICE：$x_2 = 1$")
    ax[0].legend(fontsize=6.5, loc="upper center", handlelength=1.6)
    ax[0].set(xlabel="$x_1$", ylabel="模型预测值", ylim=(-3.9, 4.3))
    tag(ax[0], "(a) 两组斜率相反")
    # (b)
    d = pd.read_csv(DATA / "C10_pdp_corr.csv")
    rug = pd.read_csv(DATA / "C10_pdp_corr_rug.csv").x1
    ax[1].plot(d.x, d.truth, color=sp.CONTEXT, ls=":", lw=1.2, label="真实偏效应（斜率 1）")
    ax[1].plot(d.x, d.pdp, color=B, lw=1.6, label="偏依赖，式 (10.48)")
    ax[1].plot(d.x, d.cond, color=V, lw=1.4, ls="--", label="条件均值，式 (10.49)")
    ax[1].plot(rug, np.full(len(rug), -4.3), "|", color=sp.CONTEXT, ms=4, alpha=0.3)
    ax[1].set(xlabel="$x_1$", ylabel="预测值", ylim=(-4.6, 4.6))
    ax[1].legend(fontsize=6.3, loc="upper left", handlelength=1.8)
    ax[1].text(2.45, -2.35, "$x_1 = \\pm 2$ 处，偏依赖\n用到的点近九成\n在数据云之外", fontsize=6.2, ha="right",
               va="top", color=sp.INK2)
    tag(ax[1], "(b) $x_1$、$x_2$ 相关，$\\rho = 0.95$")
    # (c)
    d = pd.read_csv(DATA / "C10_pdp_link.csv")
    cols = [S, G, V]
    for (i, t), q in d.groupby(["id", "tert"]):
        ax[2].plot(q.x, q.c_prob, color=cols[t], lw=0.4, alpha=0.18)
    for t, lab in enumerate(("预测风险低三分之一", "中三分之一", "高三分之一")):
        m = d[d.tert == t].groupby("x").c_prob.median()
        ax[2].plot(m.index, m.values, color=cols[t], lw=2.0, label=lab)
    ax[2].legend(fontsize=6.3, loc="upper left", handlelength=1.6, title="粗线：各组中位数", title_fontsize=6.3)
    ax[2].set(xlabel="age（岁）", ylabel="相对 15 岁的预测概率变化", ylim=(-0.01, 0.56))
    ax[2].text(64, 0.01, "logit 尺度上 462 条线\n完全重合（斜率 0.045）", fontsize=6.2, ha="right", color=sp.INK2)
    tag(ax[2], "(c) SAheart，logistic 回归")
    sp.save(fig, OUT / "C10-pdp")


def fig_imp():
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.7), gridspec_kw=dict(width_ratios=[1.15, 0.9, 1.0], wspace=0.42))
    # (a)
    d = pd.read_csv(DATA / "C10_imp_split.csv").groupby("rho").mean()
    xs = np.arange(len(d))
    for c, col, ls, lab in (("x1", B, "-", "$x_1$"), ("x3", G, "-", "$x_3$（独立）"), ("x2", O, "-", "$x_2$（$x_1$ 的相关副本）"),
                            ("x12", sp.INK, "--", "$x_1$、$x_2$ 一起置换"), ("loco1", V, ":", "去掉 $x_1$ 重拟合")):
        ax[0].plot(xs, d[c], color=col, ls=ls, marker="o", ms=3, lw=1.3, label=lab)
    ax[0].set_xticks(xs, ["%g" % r for r in d.index], fontsize=7)
    ax[0].axhline(0, color=sp.GRID, lw=0.8, zorder=0)
    ax[0].set(xlabel="$x_1$ 与 $x_2$ 的相关系数 $\\rho$（刻度不等距）", ylabel="测试集均方误差的增加", ylim=(-0.1, 3.1))
    ax[0].legend(fontsize=5.6, loc="upper right", handlelength=1.3, ncol=2, columnspacing=0.6, borderaxespad=0.3,
                 handletextpad=0.4)
    tag(ax[0], "(a) 随机森林的置换重要性")
    # (b)
    d = pd.read_csv(DATA / "C10_shap_valuefn.csv")
    m = d.groupby("method")[["phi1", "phi2", "phi3"]].apply(lambda t: t.abs().mean())
    meths = [("TreeSHAP", S, "TreeSHAP（路径依赖）"), ("介入式", B, "介入式（边际）"), ("条件式", V, "条件期望")]
    w = 0.26
    for k, (mm, col, lab) in enumerate(meths):
        ax[1].bar(np.arange(3) + (k - 1) * w, m.loc[mm].values, width=w, color=col, label=lab)
    ax[1].set_xticks(range(3), ["$x_1$", "$x_2$\n（模型不用）", "$x_3$"], fontsize=7)
    for k in (0, 1):
        ax[1].text(1 + (k - 1) * w, 0.02, "0", ha="center", fontsize=6.5, color=sp.INK2)
    ax[1].set(ylabel="平均 $|\\phi_j|$（150 个点）", ylim=(0, 1.36))
    ax[1].legend(fontsize=6.2, loc="upper right", handlelength=1.2)
    tag(ax[1], "(b) 三种价值函数")
    # (c)
    d = pd.read_csv(DATA / "C10_overfit.csv")
    y = np.arange(len(d))[::-1]
    pf = d.pfi_test / d.pfi_test.max() * 100
    sh = d.shap_test / d.shap_test.max() * 100
    ax[2].barh(y + 0.2, sh, height=0.38, color=P, label="平均 $|$SHAP$|$")
    ax[2].barh(y - 0.2, pf.clip(lower=0), height=0.38, color=O, label="置换重要性")
    ax[2].set_yticks(y, ["$x_{%s}$" % f[1:] + ("（信号）" if s else "") for f, s in zip(d.feature, d.signal)], fontsize=6.5)
    ax[2].set(xlabel="占最大值的百分比（测试集）", xlim=(0, 105))
    ax[2].legend(fontsize=6.3, loc="lower right", handlelength=1.2)
    ax[2].text(103, 6.3, "噪声特征的置换\n重要性都接近 0", fontsize=6.2, ha="right", va="center", color=sp.INK2)
    tag(ax[2], "(c) 过拟合的 boosting")
    sp.save(fig, OUT / "C10-imp")


if __name__ == "__main__":
    fig_pdp()
    fig_imp()
