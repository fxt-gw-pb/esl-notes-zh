"""第 3 章 3.1–3.4 节（S03）补充图。先运行 code/S03_prostate.R 生成 code/data/S03_*.csv。
运行：python3 code/supfig_S03.py（任意目录均可；约 1 分钟，单核）"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import lars_path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, Arc  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
VARS = ["lcavol", "lweight", "age", "lbph", "svi", "lcp", "gleason", "pgg45"]

d = pd.read_csv(DATA / "S03_prostate_std.csv")
tr = d.train.to_numpy().astype(bool)
X = d.loc[tr, VARS].to_numpy()          # 全部 97 例标准化后取训练集（与表 3.2 一致）
y = d.lpsa.to_numpy()[tr]
N, p = X.shape
Xc = X - X.mean(0)
yc = y - y.mean()
beta_ls = np.linalg.lstsq(Xc, yc, rcond=None)[0]
sigma2 = np.sum((yc - Xc @ beta_ls) ** 2) / (N - p - 1)
print(f"N={N}, p={p}, sigma2_hat={sigma2:.3f}, beta_ls={np.round(beta_ls, 3)}")


# ---- 1. 联合置信域与单个置信区间（3.2 节，式 (3.14)–(3.15)） ----
def ellipse_pair(ax, i, j, color):
    XtX_inv = np.linalg.inv(np.c_[np.ones(N), X].T @ np.c_[np.ones(N), X])[1:, 1:]
    S = sigma2 * XtX_inv[np.ix_([i, j], [i, j])]
    c = beta_ls[[i, j]]
    r2 = stats.chi2.ppf(0.95, 2)
    w, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(c, 2 * np.sqrt(r2 * w[1]), 2 * np.sqrt(r2 * w[0]), angle=ang,
                         fc=color, alpha=0.18, ec=color, lw=1.0))
    z = stats.norm.ppf(0.975)
    se = np.sqrt(np.diag(S))
    ax.add_patch(plt.Rectangle(c - z * se, 2 * z * se[0], 2 * z * se[1], fill=False,
                               ec=sp.INK2, lw=0.8, ls="--"))
    ax.plot(*c, "o", color=color, ms=3.5)
    ax.axhline(0, color=sp.CONTEXT, lw=0.6); ax.axvline(0, color=sp.CONTEXT, lw=0.6)
    rho = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
    ax.set_xlabel(rf"$\beta$（{VARS[i]}）"); ax.set_ylabel(rf"$\beta$（{VARS[j]}）")
    ax.set_title(f"{VARS[i]} 与 {VARS[j]}：估计的相关系数 {rho:.2f}", fontsize=8)
    lo = np.minimum(c - 1.25 * np.sqrt(r2) * se, -0.05); hi = c + 1.25 * np.sqrt(r2) * se
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    inside = (c @ np.linalg.solve(S, c)) <= r2
    print(f"[图1] {VARS[i]},{VARS[j]}: rho={rho:.2f}, 原点在联合 95% 域内? {inside}")


fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
ellipse_pair(axes[0], VARS.index("lcavol"), VARS.index("lcp"), sp.BLUE)
ellipse_pair(axes[1], VARS.index("gleason"), VARS.index("pgg45"), sp.VERMILLION)
axes[0].plot([], [], color=sp.BLUE, lw=6, alpha=0.3, label="联合 95% 置信域")
axes[0].plot([], [], color=sp.INK2, ls="--", lw=0.8, label="两个单独的 95% 区间")
axes[0].legend(loc="upper right", fontsize=7)
fig.tight_layout()
sp.save(fig, OUT / "S03-confset")


# ---- 2. 偏倚–方差：以 prostate 的设计矩阵为例的岭回归（3.2.2 节，式 (3.20)、(3.22)） ----
U, dj, Vt = np.linalg.svd(Xc, full_matrices=False)
theta = Vt @ beta_ls                       # 真参数在主成分坐标下的分量（取 beta_ls 为“真值”）
lams = np.r_[0, np.exp(np.linspace(np.log(1e-2), np.log(1e4), 500))]
dfs, b2, var = [], [], []
for lam in lams:
    s = dj ** 2 / (dj ** 2 + lam)          # 收缩因子
    dfs.append(s.sum())
    b2.append(np.sum((dj * (s - 1) * theta) ** 2) / N)   # 训练点上 (E f~ - f)^2 的平均
    var.append(sigma2 * np.sum(s ** 2) / N)               # 训练点上 Var(f~) 的平均
dfs, b2, var = map(np.array, (dfs, b2, var))
mse = b2 + var
k = np.argmin(mse)
print(f"[图2] 最小 MSE 在 df={dfs[k]:.2f}（lambda={lams[k]:.2f}），MSE {mse[k]:.4f} vs 最小二乘 {mse[0]:.4f}")
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.plot(dfs, b2, color=sp.ORANGE, label="偏倚平方")
ax.plot(dfs, var, color=sp.BLUE, label="方差")
ax.plot(dfs, mse, color=sp.INK, lw=1.8, label="均方误差 = 偏倚平方 + 方差")
ax.plot(dfs[0], mse[0], "o", color=sp.INK, ms=4)
ax.annotate(f"最小二乘（无偏）：{mse[0]:.3f}", (dfs[0], mse[0]), xytext=(7.7, 0.085), fontsize=7.5,
            arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.6))
ax.plot(dfs[k], mse[k], "o", color=sp.VERMILLION, ms=4)
ax.annotate(f"最小处 df = {dfs[k]:.1f}：{mse[k]:.3f}", (dfs[k], mse[k]), xytext=(4.95, 0.043),
            fontsize=7.5, arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.6))
ax.set_xlim(8.15, 3); ax.set_ylim(0, 0.12)
ax.set_xlabel(r"有效自由度 df($\lambda$)（往右 $\lambda$ 增大，收缩增多）")
ax.set_ylabel("在 67 个训练点上平均")
ax.legend(loc="upper left", fontsize=7)
sp.save(fig, OUT / "S03-biasvar")


# ---- 3. 逐次正交化：lcp 的“调整后”系数（3.2.3 节，式 (3.28)） ----
j = VARS.index("lcp")
others = np.c_[np.ones(N), np.delete(X, j, axis=1)]
z = X[:, j] - others @ np.linalg.lstsq(others, X[:, j], rcond=None)[0]   # lcp 对其余变量的残差
ry = y - others @ np.linalg.lstsq(others, y, rcond=None)[0]
b_simple = np.polyfit(X[:, j], y, 1)[0]
b_adj = (z @ y) / (z @ z)
ratio = (z @ z) / np.sum((X[:, j] - X[:, j].mean()) ** 2)
print(f"[图3] 一元斜率 {b_simple:.3f}；(3.28) 的系数 {b_adj:.3f}（应等于表 3.2 的 -0.29）；"
      f"||z||^2/||x-xbar||^2 = {ratio:.3f}（VIF = {1 / ratio:.2f}）")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharex=True)
ax = axes[0]
ax.scatter(X[:, j], y, s=10, color=sp.BLUE, alpha=0.6, lw=0)
xx = np.linspace(-1.2, 3.2, 10)
ax.plot(xx, y.mean() + b_simple * (xx - X[:, j].mean()), color=sp.VERMILLION)
ax.set_title(f"lpsa 对 lcp 的一元回归：斜率 {b_simple:.2f}", fontsize=8)
ax.set_xlabel("lcp（标准化）"); ax.set_ylabel("lpsa")
ax = axes[1]
ax.scatter(z, ry, s=10, color=sp.GREEN, alpha=0.7, lw=0)
ax.plot(xx, b_adj * xx, color=sp.VERMILLION)
ax.set_title(f"对其余 7 个变量取残差后：斜率 {b_adj:.2f}", fontsize=8)
ax.set_xlabel(r"$\mathbf{z}$：lcp 对其余变量回归的残差"); ax.set_ylabel("lpsa 对其余变量回归的残差")
fig.tight_layout()
sp.save(fig, OUT / "S03-partial")


# ---- 4. 子集选择的不稳定：自助重抽 500 次（3.3 节） ----
sel = pd.read_csv(DATA / "S03_boot_select.csv")
bc = pd.read_csv(DATA / "S03_boot_coef.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
cols = [sp.BLUE if f else sp.LIGHT for f in sel.full]
ax.barh(range(p)[::-1], sel.freq, color=cols)
ax.set_yticks(range(p)[::-1]); ax.set_yticklabels(sel["var"])
for i, f in enumerate(sel.freq):
    ax.text(f + 0.01, p - 1 - i, f"{f:.2f}", va="center", fontsize=7, color=sp.INK2)
ax.set_xlim(0, 1.12); ax.set_xlabel("500 个自助样本中被选中的比例")
ax.set_title("AIC 向后逐步选择（蓝色：原训练集选中）", fontsize=8)
ax = axes[1]
v = bc[bc["var"] == "lcp"]
bins = np.linspace(-0.9, 0.35, 42)
ax.hist(v.ls, bins=bins, histtype="step", color=sp.INK2, lw=0.9, label="最小二乘（全部 8 个变量）")
ax.hist(v.step, bins=bins, color=sp.VERMILLION, alpha=0.55, label="逐步选择（未选中记为 0）")
ax.hist(v.ridge, bins=bins, color=sp.BLUE, alpha=0.55, label=r"岭回归（df = 5 的 $\lambda$）")
print(f"[图4] lcp 系数自助标准差：最小二乘 {v.ls.std():.3f}，逐步 {v.step.std():.3f}，岭 {v.ridge.std():.3f}；"
      f"逐步记为 0 的比例 {(v.step == 0).mean():.2f}")
ax.set_xlabel("lcp 的系数"); ax.set_ylabel("自助样本数")
ax.set_title("同一批自助样本上 lcp 的系数", fontsize=8)
ax.legend(loc="upper left", fontsize=6.8)
fig.tight_layout()
sp.save(fig, OUT / "S03-bootselect")


# ---- 5. 最小角回归的几何：前两个进入的变量张成的平面（3.3.3、3.4.4 节） ----
Xn = Xc / np.linalg.norm(Xc, axis=0)               # 算法 3.2 第 1 步：均值 0、长度 1
alphas, active, coefs = lars_path(Xn, yc, method="lar")
i1, i2 = active[0], active[1]
print(f"[图5] LAR 前两个进入的变量：{VARS[i1]}、{VARS[i2]}")
x1 = Xc[:, i1] / np.linalg.norm(Xc[:, i1]); x2 = Xc[:, i2] / np.linalg.norm(Xc[:, i2])
e1 = x1; e2 = x2 - (x2 @ e1) * e1; e2 /= np.linalg.norm(e2)
P = lambda v: np.array([v @ e1, v @ e2])          # 平面上的二维坐标
a1, a2 = P(x1), P(x2)
if (x1 @ yc) < 0: a1 = -a1
if (x2 @ yc) < 0: a2 = -a2                         # 都取与 y 正相关的方向
ybar2 = P(yc)                                      # y 在平面上的投影（两变量最小二乘拟合）
ang = np.degrees(np.arccos(a1 @ a2))
print(f"    x1、x2 夹角 {ang:.1f} 度")
# LAR：沿 a1 走 gamma，使残差与 a1、a2 的内积相等
g = (ybar2 @ a1 - ybar2 @ a2) / (1 - a1 @ a2)
mu1 = g * a1
u2 = (a1 + a2) / np.linalg.norm(a1 + a2)            # 角平分线方向
rdir = (ybar2 - mu1) / np.linalg.norm(ybar2 - mu1)
# 向前逐步：第一步就到 y 在 a1 上的投影
fs1 = (ybar2 @ a1) * a1
# 3.3.3 节的向前分步：每步选与残差相关最大的变量，加上残差对它的一元回归系数
path = [np.zeros(2)]
for _ in range(14):
    r = ybar2 - path[-1]
    c1, c2 = r @ a1, r @ a2
    path.append(path[-1] + (c1 * a1 if abs(c1) >= abs(c2) else c2 * a2))
path = np.array(path)
fig, ax = plt.subplots(figsize=(5.8, 2.7))
L1, L2 = 9.6, 3.9 / a2[1]
ax.plot([0, L1 * a1[0]], [0, L1 * a1[1]], color=sp.CONTEXT, lw=0.9)
ax.plot([0, L2 * a2[0]], [0, L2 * a2[1]], color=sp.CONTEXT, lw=0.9)
ax.text(L1 * a1[0] + 0.1, L1 * a1[1] - 0.05, r"$\mathbf{x}_1$（" + VARS[i1] + "）", fontsize=7.5,
        color=sp.INK2, va="center")
ax.text(L2 * a2[0] + 0.1, L2 * a2[1], r"$\mathbf{x}_2$（" + VARS[i2] + "）", fontsize=7.5, color=sp.INK2)
ax.plot([mu1[0], mu1[0] + 2.0 * a2[0]], [mu1[1], mu1[1] + 2.0 * a2[1]], color=sp.CONTEXT, lw=0.7, ls=":")
ax.plot(*path.T, color=sp.GREEN, lw=0.9, marker="o", ms=2, label="向前分步（3.3.3 节）")
ax.plot([0, fs1[0], ybar2[0]], [0, fs1[1], ybar2[1]], color=sp.BLUE, lw=1.1, ls="--",
        marker="s", ms=3, label="向前逐步")
mu2 = P(Xn @ coefs[:, 2])                          # 完整问题中第 2 步结束处（第三个变量追平）
print(f"    第 2 步结束于 {np.round(mu2, 3)}（在角平分线上？偏离 "
      f"{abs(np.cross(rdir, mu2 - mu1)):.2e}），第三个进入的变量：{VARS[active[2]]}")
ax.plot([0, mu1[0], mu2[0]], [0, mu1[1], mu2[1]], color=sp.VERMILLION, lw=1.8,
        marker="o", ms=3.5, label="最小角回归")
ax.plot([mu2[0], ybar2[0]], [mu2[1], ybar2[1]], color=sp.VERMILLION, lw=1.0, ls=":")
ax.annotate(f"{VARS[active[2]]} 追平", mu2, xytext=(mu2[0] + 0.9, mu2[1] + 0.05),
            fontsize=6.8, color=sp.VERMILLION, va="center",
            arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.6))
ax.plot(*ybar2, "*", color=sp.INK, ms=9, zorder=5)
ax.text(ybar2[0] - 0.2, ybar2[1] + 0.3, r"$\bar{\mathbf{y}}_2$（两变量最小二乘拟合）", fontsize=7.5, ha="right")
ax.text(mu1[0], mu1[1] - 0.45, r"$\hat{\boldsymbol{\mu}}_1$", fontsize=8.5, color=sp.VERMILLION, ha="center")
deg = lambda v: np.degrees(np.arctan2(v[1], v[0]))
ax.add_patch(Arc(mu1, 1.0, 1.0, theta1=deg(a1), theta2=deg(rdir), color=sp.VERMILLION, lw=0.8))
ax.add_patch(Arc(mu1, 1.3, 1.3, theta1=deg(rdir), theta2=deg(a2), color=sp.VERMILLION, lw=0.8))
ax.text(mu1[0] + 0.72, mu1[1] + 0.12, "等角", fontsize=6.8, color=sp.VERMILLION, ha="left")
ax.set_xlim(-0.3, 13.2); ax.set_ylim(-0.8, 4.3)
ax.set_aspect("equal"); ax.axis("off")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=7)
sp.save(fig, OUT / "S03-largeom")
print(f"    LAR 第一步停在 gamma={g:.3f}（向前逐步走到 {ybar2 @ a1:.3f}）；角平分线与 ybar2-mu1 夹角 "
      f"{np.degrees(np.arccos(np.clip(u2 @ rdir, -1, 1))):.2f} 度（应为 0）")


if os.environ.get("SKIP_DFMC"):   # 只改前几张图时跳过最慢的第 6 张
    sys.exit(0)

# ---- 6. 有效自由度的蒙特卡罗估计（3.4.4 节，式 (3.60)） ----
rng = np.random.default_rng(2026)
B = 2000
subsets = {k: list(itertools.combinations(range(p), k)) for k in range(1, p + 1)}


def fits_all(yv):
    """返回 k = 1..p 时最优子集、向前逐步、LAR 的拟合值（都是中心化后的，不含截距）"""
    yv = yv - yv.mean()
    out = {"best": [], "fwd": [], "lar": []}
    for k in range(1, p + 1):
        best, brss = None, np.inf
        for S in subsets[k]:
            XS = Xc[:, S]; b = np.linalg.lstsq(XS, yv, rcond=None)[0]; rss = np.sum((yv - XS @ b) ** 2)
            if rss < brss: brss, best = rss, XS @ b
        out["best"].append(best)
    act = []
    for k in range(1, p + 1):
        cand = [c for c in range(p) if c not in act]
        rs = [np.sum((yv - Xc[:, act + [c]] @ np.linalg.lstsq(Xc[:, act + [c]], yv, rcond=None)[0]) ** 2)
              for c in cand]
        act.append(cand[int(np.argmin(rs))])
        out["fwd"].append(Xc[:, act] @ np.linalg.lstsq(Xc[:, act], yv, rcond=None)[0])
    _, _, cf = lars_path(Xc, yv, method="lar")
    out["lar"] = [Xc @ cf[:, k] for k in range(1, p + 1)]
    return {m: np.array(v) for m, v in out.items()}


res = {}
for scen, bstar in [("强信号：真值取表 3.2 的系数", beta_ls), ("纯噪声：真值全为 0", np.zeros(p))]:
    mu = Xc @ bstar
    eps = rng.normal(0, np.sqrt(sigma2), size=(B, N))
    F = {m: np.zeros((B, p, N)) for m in ("best", "fwd", "lar")}
    for b in range(B):
        f = fits_all(mu + eps[b])
        for m in F: F[m][b] = f[m]
    # df = sum_i Cov(yhat_i, y_i) / sigma^2，y_i = mu_i + eps_i（扣除截距）
    ec = eps - eps.mean(0)
    res[scen] = {m: np.einsum("bkn,bn->k", F[m] - F[m].mean(0), ec) / (B - 1) / sigma2 for m in F}
    print(f"[图6] {scen}：", {m: np.round(v, 2) for m, v in res[scen].items()})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
ks = np.arange(1, p + 1)
for ax, (scen, r) in zip(axes, res.items()):
    ax.plot([0, p], [0, p], color=sp.CONTEXT, lw=0.8, ls="--", label="df = k（事先固定的 k 个变量）")
    ax.plot(ks, r["best"], "o-", color=sp.BLUE, ms=3, label="最优子集")
    ax.plot(ks, r["fwd"], "s-", color=sp.ORANGE, ms=3, label="向前逐步")
    ax.plot(ks, r["lar"], "^-", color=sp.VERMILLION, ms=3, label="最小角回归（k 步）")
    ax.set_title(scen, fontsize=8); ax.set_xlabel("模型中的变量个数 k")
    ax.set_xlim(0, 8.3); ax.set_ylim(0, None)
axes[0].set_ylabel(r"有效自由度 df($\hat{\mathbf{y}}$)（扣除截距）")
axes[1].legend(loc="lower right", fontsize=6.8)
fig.tight_layout()
sp.save(fig, OUT / "S03-dfmc")
