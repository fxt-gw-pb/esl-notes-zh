"""C05（卷一末专题：Steyerberg 第 15–16 章 + RMS 第 5 章）补充图。运行：python3 code/supfig_C05.py（几秒）。
输出 figures/sup/C05-*.pdf/.png；数字打印到标准输出（存为 code/supfig_C05.out）。
  C05-dca-calib：(a) 区分度相同（同一个线性预测值的单调变换）、校准不同的四个模型的决策曲线；
                 (b) 校准良好时，模型净获益比“全部治疗”“全部不治疗”中较好者多出的部分随阈值的变化（三种区分度）。
全部用“总体”计算：z ~ N(0,1)，真实风险 p(z) = expit(alpha + beta z)，在 z 的细网格上数值积分，没有抽样误差，不用任何真实数据。
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"

Z = np.linspace(-8, 8, 20001)
W = norm.pdf(Z)
W = W / W.sum()          # z 的概率权重
PI = 0.20                # 发生率


def alpha_for(beta, pi=PI):
    return brentq(lambda a: (expit(a + beta * Z) * W).sum() - pi, -20, 20)


def c_stat(p_true, score):
    """总体 c 统计量：病例与非病例随机各取一个，病例得分更高的概率（得分是 z 的单调增函数时与得分无关）。"""
    o = np.argsort(score)
    case, ctrl = (p_true * W)[o], ((1 - p_true) * W)[o]
    ctrl_below = np.cumsum(ctrl) - ctrl
    return float((case * (ctrl_below + ctrl / 2)).sum() / (case.sum() * ctrl.sum()))


def net_benefit(p_true, p_hat, pt):
    """NB = TP/n - w FP/n，w = pt/(1-pt)，按 p_hat >= pt 治疗。"""
    pt = np.atleast_1d(pt)[:, None]
    treat = p_hat[None, :] >= pt
    tp = (treat * (p_true * W)).sum(1)
    fp = (treat * ((1 - p_true) * W)).sum(1)
    return tp - pt[:, 0] / (1 - pt[:, 0]) * fp


PT = np.linspace(0.001, 0.6, 600)   # 步长 0.001，含 0.200
nb_all = PI - (1 - PI) * PT / (1 - PT)          # 全治：TP = pi，FP = 1 - pi

# ---- (a) 同一区分度、四种校准 ----
beta = 1.45
a0 = alpha_for(beta)
lp = a0 + beta * Z
p = expit(lp)
c0 = logit(PI)
models = [
    ("校准良好", expit(lp), sp.BLUE, "-"),
    ("整体高估（截距 +1）", expit(lp + 1), sp.VERMILLION, "-"),
    ("整体低估（截距 $-$1）", expit(lp - 1), sp.GREEN, "-"),
    ("过于极端（校准斜率 0.6）", expit(c0 + (lp - c0) / 0.6), sp.ORANGE, "-"),
]
print(f"(a) beta = {beta}，alpha = {a0:.3f}，发生率 = {(p * W).sum():.3f}，c = {c_stat(p, lp):.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax1.axhline(0, color=sp.CONTEXT, lw=0.9, ls="--", label="全部不治疗")
ax1.plot(PT, nb_all, color=sp.INK2, lw=1.0, label="全部治疗")
for lab, ph, col, ls in models:
    nb = net_benefit(p, ph, PT)
    ax1.plot(PT, nb, color=col, lw=1.4, ls=ls, label=lab)
    best_default = np.maximum(nb_all, 0)
    bad = nb < best_default - 1e-4
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    rng_txt = "、".join(f"{PT[s0]:.3f}–{PT[e0 - 1]:.3f}" for s0, e0 in zip(edges[::2], edges[1::2])) or "无"
    i10, i30 = np.argmin(abs(PT - 0.10)), np.argmin(abs(PT - 0.30))
    print(f"  {lab:<18s} c = {c_stat(p, ph):.3f}；NB(0.10) = {nb[i10]:.4f}，NB(0.30) = {nb[i30]:.4f}；"
          f"低于较好默认策略（差 > 1e-4）的阈值区间 {rng_txt}")
ax1.axvline(PI, color=sp.LIGHT, lw=0.8)
ax1.text(PI + 0.005, 0.185, "发生率", color=sp.INK2, fontsize=7, va="top")
ax1.set_xlim(0, 0.6)
ax1.set_ylim(-0.03, 0.2)
ax1.set_xlabel("阈值概率 $p_t$")
ax1.set_ylabel("净获益（每位患者）")
ax1.set_title(f"(a) 区分度相同（c = {c_stat(p, lp):.2f}），校准不同")
ax1.legend(loc="upper right", fontsize=6.6, handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)

# ---- (b) 校准良好时，比较好的默认策略多出的净获益 ----
for beta_b, col in [(0.85, sp.SKY), (1.45, sp.BLUE), (2.6, sp.PURPLE)]:
    a_b = alpha_for(beta_b)
    lp_b = a_b + beta_b * Z
    p_b = expit(lp_b)
    gain = net_benefit(p_b, p_b, PT) - np.maximum(nb_all, 0)
    k = np.argmax(gain)
    ax2.plot(PT, gain, color=col, lw=1.4, label=f"c = {c_stat(p_b, lp_b):.2f}")
    ax2.plot(PT[k], gain[k], "o", color=col, ms=3.5)
    print(f"(b) beta = {beta_b}，c = {c_stat(p_b, lp_b):.3f}：增益最大处 p_t = {PT[k]:.3f}，最大增益 = {gain[k]:.4f}；"
          f"模型自身 NB 在 p_t = {PT[0]:.3f} 处 = {net_benefit(p_b, p_b, PT[:1])[0]:.4f}（随 p_t 单调减）")
ax2.axvline(PI, color=sp.LIGHT, lw=0.8)
ax2.set_xlim(0, 0.6)
ax2.set_ylim(0, None)
ax2.set_xlabel("阈值概率 $p_t$")
ax2.set_ylabel("NB(模型) $-$ max{NB(全部治疗), 0}")
ax2.set_title("(b) 校准良好：增益在 $p_t$ = 发生率处最大")
ax2.legend(loc="upper right", fontsize=7, borderaxespad=0.3)
fig.tight_layout(w_pad=1.2)
sp.save(fig, OUT / "C05-dca-calib")
