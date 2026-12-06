"""S08（第 5 章 5.1–5.5 节）补充图。运行：python3 code/supfig_S08.py（任意目录均可，约半分钟）。
输出 figures/sup/S08-*.pdf/.png。
数据：code/data/S08_bone.csv、S08_saheart_*.csv 都由 code/S08_supfig_data.R 生成（来自 ElemStatLearn）。
平滑样条按 Reinsch 形式精确计算：在互不相同的结点 t_1 < ... < t_n 上，罚项 ∫ f''^2 = f^T K f，
K = Q R^{-1} Q^T（Green & Silverman 1994，第 2.1 节），拟合值 f_hat = (W + lambda K)^{-1} W y_bar（W 为各结点的重复数）。"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
OUT.mkdir(parents=True, exist_ok=True)
DATA = HERE / "code" / "data"
rng = np.random.default_rng(5)
warnings.filterwarnings("ignore")


def reinsch_K(t):
    """自然三次样条的罚矩阵 K（f^T K f = ∫ f''^2），t 为严格递增的结点。"""
    n = len(t)
    h = np.diff(t)
    Q = np.zeros((n, n - 2))
    R = np.zeros((n - 2, n - 2))
    for j in range(1, n - 1):
        Q[j - 1, j - 1] = 1 / h[j - 1]
        Q[j, j - 1] = -1 / h[j - 1] - 1 / h[j]
        Q[j + 1, j - 1] = 1 / h[j]
        R[j - 1, j - 1] = (h[j - 1] + h[j]) / 3
        if j < n - 2:
            R[j - 1, j] = R[j, j - 1] = h[j] / 6
    return Q @ np.linalg.solve(R, Q.T)


def spectrum(t, w):
    """加权情形 S = (W + lam K)^{-1} W 的特征值为 1 / (1 + lam d_k)，d_k 是 W^{-1/2} K W^{-1/2} 的特征值。"""
    K = reinsch_K(t)
    Wh = 1 / np.sqrt(w)
    d, U = np.linalg.eigh(Wh[:, None] * K * Wh[None, :])
    return np.clip(d, 0, None), U


def lam_for_df(d, df):
    lo, hi, mid = -20.0, 20.0, 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if (1 / (1 + 10 ** mid * d)).sum() > df:
            lo = mid
        else:
            hi = mid
    return 10 ** mid


bone = pd.read_csv(DATA / "S08_bone.csv")
male = bone[bone.gender == "male"]
ages, cnt = np.unique(male.age.values, return_counts=True)
a01 = (ages - ages.min()) / (ages.max() - ages.min())


# ---- 1. 5.4.1 节：同为 6 个自由度时，回归样条（投影）与平滑样条（收缩）的特征值 ----
d01, _ = spectrum(a01, cnt.astype(float))
lam6 = lam_for_df(d01, 6)
rho = 1 / (1 + lam6 * d01)
kk = np.arange(1, 26)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
a1.step(kk, (kk <= 6).astype(float), where="mid", color=sp.VERMILLION, lw=1.4, label="回归样条（6 个基函数）")
a1.plot(kk, rho[:25], "o-", color=sp.BLUE, ms=3.5, lw=1.3, label="平滑样条（df$_\\lambda$ = 6）")
a1.set_xlabel("特征向量序号 k（越大越“弯曲”）")
a1.set_ylabel("特征值（该方向保留的比例）")
a1.set_ylim(-0.05, 1.12)
a1.legend(frameon=False, fontsize=7.5, loc="upper right")
a1.set_title("两条线下的面积都是 6", fontsize=8)
k3 = np.arange(3, len(d01) + 1)
a2.loglog(k3, d01[2:], "o", color=sp.BLUE, ms=2.5)
ref = d01[9] * ((k3 - 1.5) / 8.5) ** 4                 # 渐近 d_k ∝ (k - 1.5)^4（前两个为 0）
a2.loglog(k3, ref, color=sp.CONTEXT, lw=1, ls="--")
a2.text(3.2, ref[np.searchsorted(k3, 40)], "虚线：按 k 的 4 次方增长", fontsize=7.5, color=sp.INK2)
a2.set_xlabel("特征向量序号 k")
a2.set_ylabel("惩罚矩阵 K 的特征值 $d_k$")
a2.set_title("越弯曲的方向罚得越重（$d_1 = d_2 = 0$ 未画）", fontsize=8)
fig.tight_layout(w_pad=1.6)
sp.save(fig, OUT / "S08-shrink-vs-project")
slope = np.polyfit(np.log(k3[7:58] - 1.5), np.log(d01[9:60]), 1)[0]
print(f"[1] 男生 {cnt.sum()} 例、{len(ages)} 个不同年龄；df=6 时 lambda({{0,1}} 尺度) = {lam6:.3g}；"
      f"rho_3..12 = {np.round(rho[2:12], 3).tolist()}；rho 之和 {rho.sum():.3f}；log d_k 对 log(k - 1.5) 的斜率（k=10..60）{slope:.2f}")


# ---- 2. 5.4.1、5.5.1 节：lambda 与 df 的对应，以及 X 换单位后 lambda 的平移 ----
fig, ax = plt.subplots(figsize=(4.8, 3.0))
units = [("年龄缩放到 [0, 1]", a01, sp.BLUE), ("年龄以“岁”计", ages, sp.VERMILLION), ("年龄以“月”计", ages * 12, sp.GREEN)]
lam_grid = np.logspace(-9, 8, 400)
lams12 = []
for lab, t, col in units:
    d, _ = spectrum(t, cnt.astype(float))
    df = np.array([(1 / (1 + l * d)).sum() for l in lam_grid])
    ax.plot(np.log10(lam_grid), df, color=col, lw=1.5, label=lab)
    l12 = lam_for_df(d, 12)
    lams12.append(l12)
    ax.plot(np.log10(l12), 12, "o", color=col, ms=4)
ax.axhline(12, color=sp.CONTEXT, lw=0.8, ls="--")
ax.text(-8.8, 13.5, "df = 12（图 5.6）", fontsize=7.5, color=sp.INK2)
ax.set_xlabel("$\\log_{10}\\lambda$（平滑参数取常用对数）")
ax.set_ylabel("有效自由度 df$_\\lambda$")
ax.set_ylim(0, 40)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
sp.save(fig, OUT / "S08-lambda-df")
span = ages.max() - ages.min()
print(f"[2] df=12 时 lambda：[0,1] {lams12[0]:.3g}，岁 {lams12[1]:.3g}，月 {lams12[2]:.3g}；"
      f"岁/[0,1] = {lams12[1] / lams12[0]:.1f}（年龄跨度^3 = {span ** 3:.1f}），月/岁 = {lams12[2] / lams12[1]:.0f}（12^3 = 1728）")


# ---- 3. 5.2.2 节：南非心脏病数据的比值比曲线（以临床参照点为基准） ----
od = pd.read_csv(DATA / "S08_saheart_or.csv")
rug = pd.read_csv(DATA / "S08_saheart_rug.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
for ax, v, ref, lab in zip(axes, ["sbp", "obesity"], [120, 25], ["收缩压 sbp（mmHg）", "肥胖指数 obesity（BMI）"]):
    s = od[od["var"] == v]
    ax.fill_between(s.x, s.lo, s.hi, color=sp.SKY, alpha=0.35, lw=0)
    ax.plot(s.x, s["or"], color=sp.BLUE, lw=1.6, label="自然样条（表 5.1 的模型）")
    ax.plot(s.x, s.or_lin, color=sp.VERMILLION, lw=1.2, ls="--", label="线性项（第 4 章的模型）")
    ax.axhline(1, color=sp.CONTEXT, lw=0.7)
    ax.axvline(ref, color=sp.CONTEXT, lw=0.7, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 30)
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"])
    ylo = ax.get_ylim()[0]
    xs = rug[v].values
    ax.plot(xs[rug.chd == 0], np.full((rug.chd == 0).sum(), ylo * 1.08), "|", color=sp.CONTEXT, ms=4, alpha=0.5)
    ax.plot(xs[rug.chd == 1], np.full((rug.chd == 1).sum(), ylo * 1.25), "|", color=sp.VERMILLION, ms=4, alpha=0.5)
    ax.set_xlim(s.x.min(), s.x.max())
    ax.set_xlabel(lab)
    ax.set_title(f"参照点 {ref}：带宽为 0", fontsize=8)
axes[0].set_ylabel("比值比（对数刻度）")
axes[0].legend(frameon=False, fontsize=7, loc="upper center")
fig.tight_layout(w_pad=1.2)
sp.save(fig, OUT / "S08-saheart-or")
print("[3] 见 code/S08_supfig_data.out")


# ---- 4. 5.5.2 节：逐点 ±2 SE 带在高曲率处覆盖不到真函数（模型 (5.22)） ----
def ftrue(x):
    return np.sin(12 * (x + 0.2)) / (x + 0.2)


N, R = 100, 4000
x = np.sort(rng.uniform(0, 1, N))
fx = ftrue(x)
d, U = spectrum(x, np.ones(N))
cov = {}
for df in [5, 9, 15]:
    lam = lam_for_df(d, df)
    S = U @ np.diag(1 / (1 + lam * d)) @ U.T
    Y = fx + rng.standard_normal((R, N))
    Fh = Y @ S.T
    se = np.sqrt((S ** 2).sum(1))                       # sigma = 1：Var(f_hat) 的对角元 = (S S^T)_ii
    cov[df] = (np.abs(Fh - fx) <= 2 * se).mean(0)
    bias = S @ fx - fx
    cov[(df, "b/se")] = np.abs(bias) / se
xx = np.linspace(0, 1, 400)
f2 = np.gradient(np.gradient(ftrue(xx), xx), xx)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.8, 3.9), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
a1.fill_between(xx, 0, np.abs(f2), color=sp.LIGHT)
a1.plot(xx, np.abs(f2), color=sp.INK2, lw=1)
a1.set_ylabel("$|f''(x)|$")
a1.set_title("真函数的弯曲程度（模型 (5.22)）", fontsize=8)
for df, col in [(5, sp.VERMILLION), (9, sp.BLUE), (15, sp.GREEN)]:
    a2.plot(x, cov[df], color=col, lw=1.3, label=f"df$_\\lambda$ = {df}（平均 {cov[df].mean():.2f}）")
a2.axhline(0.95, color=sp.INK2, lw=0.8, ls="--")
a2.text(1.0, 0.955, "名义 0.95", ha="right", va="bottom", fontsize=7, color=sp.INK2)
a2.set_ylim(0, 1.02)
a2.set_xlabel("$x$")
a2.set_ylabel("±2 SE 带盖住 $f(x)$ 的比例")
fig.tight_layout(h_pad=0.6, rect=(0, 0.07, 1, 1))
h, l = a2.get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
sp.save(fig, OUT / "S08-band-coverage")
for df in [5, 9, 15]:
    c = cov[df]
    print(f"[4] df={df}: 平均覆盖 {c.mean():.3f}，最低 {c.min():.3f}（x={x[c.argmin()]:.2f}），"
          f"|偏倚|/SE 最大 {cov[(df, 'b/se')].max():.2f}；x>0.6 的平均覆盖 {c[x > 0.6].mean():.3f}")
