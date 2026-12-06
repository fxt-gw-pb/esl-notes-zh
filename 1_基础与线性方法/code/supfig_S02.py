"""S02（第 2 章 2.5–2.9 节）补充图。运行：python3 code/supfig_S02.py（任意目录均可，约 20 秒）。
输出 figures/sup/S02-*.pdf/.png。数字与 code/S02_curse.R 的结果一致（同一模拟设定）。"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import make_smoothing_spline

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
rng = np.random.default_rng(2025)


# ---- 1. 图 2.7、2.8 背后：1 近邻估计值 y0_hat 的抽样分布（2.5 节） ----
def nn_estimates(p, f, N=1000, R=2000):
    est = np.empty(R)
    for r in range(R):
        X = rng.uniform(-1, 1, size=(N, p))
        est[r] = f(X[np.argmin((X ** 2).sum(1))][None, :])[0]
    return est


f27 = lambda X: np.exp(-8 * (X ** 2).sum(1))
f28 = lambda X: 0.5 * (X[:, 0] + 1) ** 3
ps = [1, 3, 5, 7, 10]
cols = sp.ordinal(len(ps))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3))
for ax, f, f0, title, rngx in [(axes[0], f27, 1.0, r"图 2.7 的设定：$f(X)=e^{-8\|X\|^2}$，$f(0)=1$", (0, 1.02)),
                                (axes[1], f28, 0.5, r"图 2.8 的设定：$f(X)=\frac{1}{2}(X_1+1)^3$，$f(0)=0.5$", (0, 2.0))]:
    bins = np.linspace(*rngx, 61)
    for k, (p, c) in enumerate(zip(ps, cols)):
        e = nn_estimates(p, f)
        h, _ = np.histogram(e, bins=bins)
        h = h / h.max() * 0.85                     # 每层各自归一，只看形状
        off = (len(ps) - 1 - k)
        ax.fill_between(bins[:-1], off, off + h, step="post", color=c, alpha=0.75, lw=0)
        ax.plot([e.mean()] * 2, [off, off + 0.95], color=sp.INK, lw=0.9)
    ax.axvline(f0, color=sp.VERMILLION, ls="--", lw=0.9)
    ax.set_yticks([len(ps) - 1 - k + 0.35 for k in range(len(ps))], [f"$p={p}$" for p in ps])
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_xlim(*rngx); ax.set_xlabel(r"1 近邻估计值 $\hat y_0$（2000 个训练集）")
    ax.set_title(title, fontsize=8)
sp.save(fig, OUT / "S02-nn-ridgeline")


# ---- 2. 式 (2.24)：最近邻距离的中位数随样本量 N 的变化（2.5 节） ----
N = np.logspace(1, 10, 400)
fig, ax = plt.subplots(figsize=(5.0, 3.1))
for p, c in zip([1, 2, 5, 10, 20], sp.CATEGORICAL):
    d = (-np.expm1(-np.log(2) / N)) ** (1 / p)          # 1 - (1/2)^(1/N)，避免大 N 时的舍入误差
    ax.plot(N, d, color=c, label=f"$p={p}$")
ax.axhline(0.5, color=sp.CONTEXT, ls=":", lw=0.9)
ax.text(1e10, 0.515, "0.5：已过半径的一半", ha="right", fontsize=7, color=sp.INK2)
for n0, lab in [(500, "$N=500$"), (5e5, "$N=50$ 万")]:
    ax.axvline(n0, color=sp.LIGHT, lw=0.8)
    ax.text(n0 * 1.15, 0.95, lab, fontsize=7, color=sp.INK2)
ax.plot([500], [(1 - 0.5 ** (1 / 500)) ** 0.1], "o", color=sp.INK, ms=3.5)
ax.annotate("原书的例子：0.52", (500, 0.518), (2e3, 0.78), fontsize=7, color=sp.INK,
            arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6))
ax.set_xscale("log"); ax.set_ylim(0, 1.0)
ax.set_xlabel("样本量 $N$（对数坐标）"); ax.set_ylabel("原点到最近样本点距离的中位数 $d(p,N)$")
ax.legend(loc="upper right", fontsize=7.5)
sp.save(fig, OUT / "S02-nn-distance")


# ---- 3. 式 (2.46)–(2.47)：k 近邻回归的偏倚–方差权衡（2.9 节） ----
n, sigma = 50, 0.25
x = np.linspace(-1, 1, n)                                 # 固定的训练输入 x_i
f1 = lambda t: np.exp(-8 * t ** 2)                        # 沿用图 2.7 的函数（一维）
order = np.argsort(np.abs(x[:, None] - x[None, :]), axis=1, kind="stable")  # 每个 x_i 的近邻次序


def knn_fit(y, k, x0):
    idx = np.argsort(np.abs(x0[:, None] - x[None, :]), axis=1, kind="stable")[:, :k]
    return y[idx].mean(1)


fig = plt.figure(figsize=(6.8, 3.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.6, wspace=0.28)
grid = np.linspace(-1, 1, 301)
for row, k in enumerate([1, 15]):
    ax = fig.add_subplot(gs[row, 0])
    for _ in range(30):
        y = f1(x) + rng.normal(0, sigma, n)
        ax.plot(grid, knn_fit(y, k, grid), color=sp.BLUE, lw=0.5, alpha=0.35)
    ax.plot(grid, f1(grid), color=sp.VERMILLION, lw=1.2)
    ax.set_ylim(-0.6, 1.6); ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1])
    ax.set_title(f"$k={k}$：30 个训练集的拟合" + ("（方差大）" if k == 1 else "（偏倚大）"), fontsize=7.5)
ks = np.arange(1, 41)
bias2 = np.array([np.mean((f1(x) - f1(x[order[:, :k]]).mean(1)) ** 2) for k in ks])
test = sigma ** 2 + bias2 + sigma ** 2 / ks                # 式 (2.46)，在各 x_i 上平均
train = bias2 + sigma ** 2 * (1 - 1 / ks)                 # 训练误差的期望（x_i 是自己的近邻）
ax = fig.add_subplot(gs[:, 1])
ax.plot(ks, test, color=sp.VERMILLION, label="测试误差（式 (2.46) 的期望）")
ax.plot(ks, train, color=sp.SKY, label="训练误差的期望")
ax.plot(ks, bias2, color=sp.GREEN, ls="--", lw=1.0, label="偏倚平方")
ax.plot(ks, sigma ** 2 / ks, color=sp.BLUE, ls="--", lw=1.0, label=r"方差 $\sigma^2/k$")
ax.axhline(sigma ** 2, color=sp.CONTEXT, ls=":", lw=0.9)
ax.text(39, sigma ** 2 - 0.013, r"不可约误差 $\sigma^2$", ha="left", fontsize=7, color=sp.INK2)
kbest = ks[np.argmin(test)]
ax.plot([kbest], [test.min()], "o", color=sp.VERMILLION, ms=3.5)
ax.set_xlim(40, 1)                                         # 与图 2.11 同向：越往右模型越复杂
ax.set_ylim(0, 0.24)
ax.set_xlabel("近邻个数 $k$（越往右 $k$ 越小，模型越复杂）"); ax.set_ylabel("平方误差")
ax.legend(fontsize=6.8, loc="upper right")
sp.save(fig, OUT / "S02-bias-variance")
print(f"偏倚–方差图：最优 k = {kbest}，最小测试误差 = {test.min():.4f}")


# ---- 4. 三类受限估计量（2.8 节）用在同一组数据上 ----
n4 = 60
x4 = np.sort(rng.uniform(-1, 1, n4))
y4 = f1(x4) + rng.normal(0, 0.2, n4)
grid = np.linspace(-1, 1, 301)
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4), sharey=True)
smooth = [("粗糙度惩罚：平滑样条", [(1e-4, r"$\lambda=10^{-4}$"), (1e-1, r"$\lambda=10^{-1}$")]),
          ("核方法：Gaussian 核加权平均", [(0.04, r"$\sqrt{\lambda}=0.04$"), (0.3, r"$\sqrt{\lambda}=0.3$")]),
          ("基函数：$M$ 个 Gaussian 径向基", [(15, "$M=15$"), (4, "$M=4$")])]
for ax, (title, settings) in zip(axes, smooth):
    ax.scatter(x4, y4, s=7, color=sp.CONTEXT, lw=0)
    ax.plot(grid, f1(grid), color=sp.INK2, ls=":", lw=0.9)
    for (par, lab), c in zip(settings, [sp.VERMILLION, sp.BLUE]):
        if title.startswith("粗糙度"):
            fit = make_smoothing_spline(x4, y4, lam=par)(grid)
        elif title.startswith("核"):
            w = np.exp(-0.5 * ((grid[:, None] - x4[None, :]) / par) ** 2)
            fit = (w * y4).sum(1) / w.sum(1)
        else:
            mu = np.linspace(-1, 1, par); s = 2 / (par - 1)
            B = lambda t: np.exp(-0.5 * ((t[:, None] - mu[None, :]) / s) ** 2)
            coef, *_ = np.linalg.lstsq(B(x4), y4, rcond=None)
            fit = B(grid) @ coef
        ax.plot(grid, fit, color=c, lw=1.2, label=lab)
    ax.set_title(title, fontsize=7.5); ax.set_xticks([-1, 0, 1]); ax.set_ylim(-0.5, 1.4)
    ax.legend(fontsize=6.8, loc="upper left")
axes[0].set_ylabel("$y$")
sp.save(fig, OUT / "S02-restricted")
print("done")
