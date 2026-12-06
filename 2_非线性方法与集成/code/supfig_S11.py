"""S11（第 8 章）补充图。运行：python3 code/supfig_S11.py（任意目录均可，约半分钟）。
输出 figures/sup/S11-*.pdf/.png。
  S11-em        8.5 节：表 8.1 数据上 EM 的似然面、路径、单调上升，似然无界，以及“下界—求极大”的一维示意
  S11-gibbs     8.6 节：算法 8.4 按原书写法与按条件后验抽样的对比（数据 code/data/S11_gibbs.csv，由 S11_em.R 导出）
  S11-bootbayes 8.4 节：多项自助法与 Dirichlet 后验（单纯形上），以及表 8.1 数据均值的自助法分布与贝叶斯自助法
  S11-bagging   8.7 节：一维阶跃函数上单棵回归树与 bagging 的方差、偏倚；图 8.10 的 50 次重复平均（code/data/S11_bagging_curve.csv）
  S11-stacking  8.8 节：prostate 数据上大小为 m 的最优子集模型，训练集回归、堆叠、BIC 三种权重与测试误差
记号同原书：成分 2 的比例为 pi，责任 gamma_i 是观测 i 属于成分 2 的概率；成分 1 在右（均值约 4.66）。"""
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
warnings.filterwarnings("ignore")
C = sp.CATEGORICAL  # 蓝、橙、绿、黄、紫、浅蓝

Y = np.array([-0.39, 0.12, 0.94, 1.67, 1.76, 2.44, 3.72, 4.28, 4.92, 5.53,
              0.06, 0.48, 1.01, 1.68, 1.80, 3.25, 4.12, 4.60, 5.28, 6.22])
N = len(Y)
V0 = Y.var()  # 原书的初始方差（除以 N）


def npdf(y, m, v):
    return np.exp(-(y - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


def loglik(m1, v1, m2, v2, p):
    """观测数据对数似然；参数可以是可广播的数组（最后一维留给数据）。"""
    m1, v1, m2, v2, p = (np.asarray(a, float)[..., None] for a in (m1, v1, m2, v2, p))
    return np.log((1 - p) * npdf(Y, m1, v1) + p * npdf(Y, m2, v2)).sum(-1)


def em_step(th, only_means=False):
    m1, v1, m2, v2, p = th
    g = p * npdf(Y, m2, v2) / ((1 - p) * npdf(Y, m1, v1) + p * npdf(Y, m2, v2))   # (8.42)
    m1n = np.sum((1 - g) * Y) / np.sum(1 - g)
    m2n = np.sum(g * Y) / np.sum(g)
    if only_means:
        return (m1n, v1, m2n, v2, p)
    v1n = np.sum((1 - g) * (Y - m1n) ** 2) / np.sum(1 - g)
    v2n = np.sum(g * (Y - m2n) ** 2) / np.sum(g)
    return (m1n, v1n, m2n, v2n, g.mean())


def run_em(th, iters, only_means=False):
    path = [th]
    for _ in range(iters):
        path.append(em_step(path[-1], only_means))
    return np.array(path)


# 极大似然解：从原书式的起点跑到收敛
MLE = tuple(run_em((Y[6], V0, Y[3], V0, 0.5), 500)[-1])
m1h, v1h, m2h, v2h, ph = MLE
print("MLE：mu1 = %.2f, s1 = %.2f, mu2 = %.2f, s2 = %.2f, pi = %.3f, loglik = %.2f"
      % (m1h, v1h, m2h, v2h, ph, loglik(*MLE)))

# ---- 1. S11-em ----
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.9))

# (a) 方差与 pi 固定在极大似然值，(mu1, mu2) 上的对数似然面与只更新均值的 EM 路径
g = np.linspace(-1.5, 7.0, 241)
M1, M2 = np.meshgrid(g, g, indexing="ij")
LL = loglik(M1, v1h, M2, v2h, ph)
ax = axs[0, 0]
lev = LL.max() - np.array([30, 20, 12, 8, 5, 3, 2, 1, 0.5])[::1]
cs = ax.contour(M1, M2, LL, levels=np.sort(lev), colors="0.6", linewidths=0.6, linestyles="solid")
ax.plot([-1.5, 7], [-1.5, 7], ls=":", color="0.4", lw=0.8)
starts = [(1.5, 0.0), (6.5, 3.0), (2.8, 2.2), (0.0, 6.0)]
for k, (a, b) in enumerate(starts):
    P = run_em((a, v1h, b, v2h, ph), 40, only_means=True)
    ax.plot(P[:, 0], P[:, 2], "-o", ms=2.2, lw=0.9, color=C[k], zorder=3)
    ax.plot(a, b, "s", ms=4, color=C[k], zorder=3)
i = np.unravel_index(LL.argmax(), LL.shape)
ax.plot(g[i[0]], g[i[1]], "k*", ms=8, zorder=4)
sw = np.where(M1 < M2, LL, -np.inf)
j = np.unravel_index(sw.argmax(), sw.shape)
ax.plot(g[j[0]], g[j[1]], "*", ms=8, color="0.45", zorder=4)
ax.text(g[i[0]] + 0.1, g[i[1]] - 1.0, "主峰 %.2f" % LL.max(), fontsize=7.5, ha="center")
ax.text(g[j[0]] + 0.3, g[j[1]] - 1.05, "标号互换的峰 %.2f" % sw.max(), fontsize=7.5, ha="center", color="0.3")
ax.text(5.2, 6.4, r"$\mu_1 = \mu_2$", fontsize=7.5, color="0.4")
ax.set_xlabel(r"$\mu_1$")
ax.set_ylabel(r"$\mu_2$")
ax.set_title("(a) 对数似然等高线与 EM 路径（方差、$\\pi$ 固定）", fontsize=8.5)
ax.set_aspect("equal")

# (b) 似然无界：成分 2 取全体数据的均值方差、比例 0.9，成分 1 在 (mu1, log sigma1) 上变化
ax = axs[0, 1]
mu = np.linspace(-1, 7, 801)
ls = np.linspace(-6, 1.0, 141)
MU, LS = np.meshgrid(mu, ls, indexing="ij")
Lb = loglik(MU, np.exp(2 * LS), Y.mean(), V0, 0.9)
im = ax.pcolormesh(MU, LS, Lb, cmap="viridis", vmin=-48, vmax=Lb.max(), shading="auto", rasterized=True)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label("对数似然", fontsize=7.5)
ax.plot(Y, np.full(N, 0.85), "|", color="white", ms=6)
ax.axhline(np.log(np.sqrt(0.5)), color="white", ls="--", lw=0.8)
ax.text(-0.8, np.log(np.sqrt(0.5)) + 0.15, r"$\sigma_1^2 = 0.5$（原书起点的下限）", color="white", fontsize=7)
ax.set_xlabel(r"$\mu_1$（白色短竖线是 20 个数据点）")
ax.set_ylabel(r"$\log \sigma_1$")
ax.set_title("(b) 似然无界：$\\mu_1$ 落在数据点上、$\\sigma_1 \\to 0$", fontsize=8.5)

# (c) 全部 380 个起点（所有有序的一对 y_i）跑完整 EM：对数似然随迭代单调上升
ax = axs[1, 0]
ends = []
for a in range(N):
    for b in range(N):
        if a == b:
            continue
        P = run_em((Y[a], V0, Y[b], V0, 0.5), 300)
        L = loglik(P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4])
        assert np.all(np.diff(L) > -1e-9)
        ends.append((L[30], L[-1]))
        ax.plot(np.arange(1, L.size), L[1:], color=C[0] if L[30] > -39 else C[1], lw=0.4, alpha=0.35)
ends = np.array(ends)
ax.set_xscale("log")
ax.set_ylim(-48, -38)
ax.set_xlabel("迭代次数（对数刻度）")
ax.set_ylabel("观测数据对数似然")
ax.set_title("(c) 380 个起点：每一步都不下降", fontsize=8.5)
slow = ends[:, 0] < -39
ax.text(300, -38.55, "全部到达 %.2f" % ends[:, 1].min(), ha="right", fontsize=7.5, color="k")
ax.text(290, -45.5, "橙色：%d 条在 %.2f 附近的平台上\n停留几十到两百多次" % (slow.sum(), np.median(ends[slow, 0])),
        ha="right", va="top", fontsize=7.5, color=C[1])
print("S11-em (c)：380 个起点第 300 次迭代全部 >= %.2f；第 30 次时还在平台上的 %d 个"
      % (ends[:, 1].min(), slow.sum()))

# (d) 一维示意：只把 mu1 当参数（其余取极大似然值），EM 每步先构造下界再求其极大
ax = axs[1, 1]
xs = np.linspace(-0.5, 6.5, 400)
ell = loglik(xs, v1h, m2h, v2h, ph)
ax.plot(xs, ell, color="k", lw=1.4, label=r"$\ell(\mu_1)$")
cur = 2.3
for k in range(3):
    gam = ph * npdf(Y, m2h, v2h) / ((1 - ph) * npdf(Y, cur, v1h) + ph * npdf(Y, m2h, v2h))
    # Q(mu1 | 当前) 中与 mu1 有关的部分：sum (1 - gamma_i) log phi(y_i; mu1, s1)
    q = lambda m: np.sum((1 - gam) * np.log(npdf(Y, np.asarray(m)[..., None], v1h)), -1)  # noqa: E731
    bound = loglik(cur, v1h, m2h, v2h, ph) + q(xs) - q(cur)
    nxt = np.sum((1 - gam) * Y) / np.sum(1 - gam)
    ax.plot(xs, bound, color=C[k + 1], lw=1.0, ls="--", label="第 %d 步的下界" % (k + 1))
    ax.plot(cur, loglik(cur, v1h, m2h, v2h, ph), "o", color=C[k + 1], ms=4)
    top = q(nxt) - q(cur) + loglik(cur, v1h, m2h, v2h, ph)        # 下界的极大值
    ax.plot(nxt, top, "^", color=C[k + 1], ms=3.5)
    ax.annotate("", xy=(nxt, loglik(nxt, v1h, m2h, v2h, ph)), xytext=(nxt, top),
                arrowprops=dict(arrowstyle="->", color=C[k + 1], lw=0.8))
    cur = nxt
ax.plot(cur, loglik(cur, v1h, m2h, v2h, ph), "o", color="k", ms=4)
ax.set_ylim(-75, -36)
ax.set_xlim(-0.5, 6.5)
ax.set_xlabel(r"$\mu_1$（其余参数固定在极大似然值）")
ax.set_ylabel("对数似然")
ax.set_title("(d) 每一步：在当前点贴住 $\\ell$ 的下界，再取其极大", fontsize=8.5)
ax.legend(fontsize=7, loc="upper left", frameon=False)
fig.tight_layout()
sp.save(fig, OUT / "S11-em")
plt.close(fig)

# ---- 2. S11-gibbs ----
d = pd.read_csv(DATA / "S11_gibbs.csv")
book = d[d.version == "book"]
flat = d[d.version == "flat"]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax = axs[0]
t = np.arange(1, 201)
ax.plot(t, book.mu1.values[:200], color=C[1], lw=0.6, alpha=0.6, label="原书写法")
ax.plot(t, book.mu2.values[:200], color=C[1], lw=0.6, alpha=0.6)
ax.plot(t, flat.mu1.values[:200], color=C[0], lw=0.8, label="条件后验")
ax.plot(t, flat.mu2.values[:200], color=C[0], lw=0.8)
for v in (m1h, m2h):
    ax.axhline(v, color="k", ls="--", lw=0.6)
ax.set_xlabel("Gibbs 迭代")
ax.set_ylabel(r"$\mu_1$（上）与 $\mu_2$（下）")
ax.set_title("(a) 前 200 次", fontsize=8.5)
ax.set_ylim(-3.5, 9.5)
ax.legend(fontsize=7, loc="upper center", frameon=False, ncol=2)

# 网格后验（[-2, 8]^2 上均匀先验，方差与 pi 固定），只看主峰 mu1 > mu2
gg = np.linspace(-2, 8, 501)
A, B = np.meshgrid(gg, gg, indexing="ij")
LG = loglik(A, v1h, B, v2h, ph)
PG = np.exp(LG - LG.max())
PG /= PG.sum()
swapped_mass = PG[A < B].sum()
PM = np.where(A > B, PG, 0)
PM /= PM.sum()
dens = PM.sum(1) / (gg[1] - gg[0])
ax = axs[1]
bins = np.linspace(-2, 8, 81)
ax.hist(book.mu1.values[200:], bins=bins, density=True, color=C[1], alpha=0.45, label="原书写法")
ax.hist(flat.mu1.values[200:], bins=bins, density=True, color=C[0], alpha=0.55, label="条件后验")
ax.plot(gg, dens, color="k", lw=1.0, label="网格后验（仅主峰）")
ax.set_xlim(-2, 8)
ax.set_xlabel(r"$\mu_1$")
ax.set_ylabel("密度")
ax.set_title("(b) $\\mu_1$ 的抽样（第 201–5000 次）", fontsize=8.5)
ax.legend(fontsize=6.8, loc="upper left", frameon=False)

ax = axs[2]
ps = np.sort(PG.ravel())[::-1]
cs = np.cumsum(ps)
hpd = sorted(ps[np.searchsorted(cs, q)] for q in (0.5, 0.9, 0.99))   # 50%、90%、99% 最高后验密度区域的边界
ax.contour(A, B, PG, levels=hpd, colors="0.5", linewidths=0.7, linestyles="solid")
ax.plot(book.mu1.values[200:1200], book.mu2.values[200:1200], ".", ms=1.2, color=C[1], alpha=0.5)
ax.plot(flat.mu1.values[200:1200], flat.mu2.values[200:1200], ".", ms=1.2, color=C[0], alpha=0.6)
ax.plot([-2, 8], [-2, 8], ls=":", color="0.4", lw=0.8)
ax.set_xlim(-2, 8)
ax.set_ylim(-2, 8)
ax.set_aspect("equal")
ax.set_xlabel(r"$\mu_1$")
ax.set_ylabel(r"$\mu_2$")
ax.set_title("(c) 后验有两个峰（互换的峰占 %.0f%%）" % (100 * swapped_mass), fontsize=8.5)
fig.tight_layout()
sp.save(fig, OUT / "S11-gibbs")
plt.close(fig)
print("S11-gibbs：原书写法 mu1 标准差 %.2f，条件后验 %.2f，网格主峰 %.2f；标号互换的峰占后验 %.0f%%"
      % (book.mu1.values[200:].std(), flat.mu1.values[200:].std(),
         np.sqrt((PM.sum(1) * gg ** 2).sum() - ((PM.sum(1) * gg).sum()) ** 2), 100 * swapped_mass))


# ---- 3. S11-bootbayes ----
rng = np.random.default_rng(84)
from scipy.stats import dirichlet, multinomial  # noqa: E402

cnt = np.array([7, 5, 3])
Nn = cnt.sum()
wh = cnt / Nn


def bary(w):
    w = np.atleast_2d(w)
    return w[:, 1] + w[:, 2] / 2, w[:, 2] * np.sqrt(3) / 2


fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
lat = np.array([(a, b, Nn - a - b) for a in range(Nn + 1) for b in range(Nn + 1 - a)])
pm = multinomial.pmf(lat, Nn, wh)
# Dirichlet(N w_hat) 密度的等高线
gx, gy = np.meshgrid(np.linspace(0.001, 0.999, 300), np.linspace(0.001, 0.866, 300))
w3 = gy / (np.sqrt(3) / 2)
w2 = gx - w3 / 2
w1 = 1 - w2 - w3
ok = (w1 > 1e-3) & (w2 > 1e-3) & (w3 > 1e-3)
dd = np.full(gx.shape, np.nan)
dd[ok] = dirichlet.pdf(np.vstack([w1[ok], w2[ok], w3[ok]]), cnt)
ax.contour(gx, gy, dd, levels=np.nanmax(dd) * np.array([0.05, 0.2, 0.5, 0.8]), colors=C[0], linewidths=0.9)
x, yb = bary(lat / Nn)
ax.scatter(x, yb, s=900 * pm, color=C[1], alpha=0.75, edgecolor="none", zorder=3)
ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=0.8)
xm, ym = bary(wh)
ax.plot(xm, ym, "k+", ms=8, zorder=4)
ax.text(-0.03, -0.06, "$w_1 = 1$", fontsize=7.5)
ax.text(0.93, -0.06, "$w_2 = 1$", fontsize=7.5)
ax.text(0.45, 0.89, "$w_3 = 1$", fontsize=7.5)
ax.set_xlim(-0.08, 1.08)
ax.set_ylim(-0.1, 0.95)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(a) 3 个类别、计数 (7, 5, 3)：橙点为多项自助法，\n蓝线为 Dirichlet(7, 5, 3) 后验的等高线", fontsize=8.2)
cov_m = (np.diag(wh) - np.outer(wh, wh)) / Nn
cov_d = (np.diag(wh) - np.outer(wh, wh)) / (Nn + 1)
print("S11-bootbayes (a)：协方差之比 %.3f = N/(N+1) = %.3f" % (cov_d[0, 0] / cov_m[0, 0], Nn / (Nn + 1)))

ax = axs[1]
Bm = 20000
idx = rng.integers(0, N, size=(Bm, N))
boot = Y[idx].mean(1)
wbb = rng.dirichlet(np.ones(N), size=Bm)
bb = wbb @ Y
s_ml = Y.std()
bins = np.linspace(1.0, 4.4, 70)
ax.hist(boot, bins=bins, density=True, color=C[1], alpha=0.5, label="非参数自助法（%.3f）" % boot.std())
ax.hist(bb, bins=bins, density=True, histtype="step", color=C[0], lw=1.3, label="贝叶斯自助法（%.3f）" % bb.std())
xx = np.linspace(1.0, 4.4, 300)
ax.plot(xx, npdf(xx, Y.mean(), s_ml ** 2 / N), color="k", lw=0.9, ls="--",
        label="正态 $N(\\bar{y}, \\hat{\\sigma}^2/N)$（%.3f）" % (s_ml / np.sqrt(N)))
ax.set_xlabel("表 8.1 数据的均值（括号内为标准差）")
ax.set_ylabel("密度")
ax.set_title("(b) 数据扰动与参数扰动给出几乎相同的分布", fontsize=8.5)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.set_ylim(0, 1.25)
fig.tight_layout()
sp.save(fig, OUT / "S11-bootbayes")
plt.close(fig)
print("S11-bootbayes (b)：均值的标准差 自助法 %.3f，贝叶斯自助法 %.3f，正态 %.3f；sqrt(N/(N+1)) = %.3f"
      % (boot.std(), bb.std(), s_ml / np.sqrt(N), np.sqrt(N / (N + 1))))

# ---- 4. S11-bagging ----
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

rng = np.random.default_rng(87)
NB, BB, RB, SIG = 50, 100, 200, 0.5
xg = np.linspace(0, 1, 201)
ftrue = (xg > 0.5).astype(float)


def tree_fit(x, y):
    return DecisionTreeRegressor(min_samples_leaf=5, random_state=0).fit(x[:, None], y)


def one_set(rng):
    x = rng.uniform(0, 1, NB)
    y = (x > 0.5) + rng.normal(0, SIG, NB)
    single = tree_fit(x, y).predict(xg[:, None])
    bag = np.zeros_like(xg)
    for _ in range(BB):
        i = rng.integers(0, NB, NB)
        bag += tree_fit(x[i], y[i]).predict(xg[:, None])
    return x, y, single, bag / BB


fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.6))
x0, y0, s0, b0 = one_set(rng)
ax = axs[0]
ax.plot(x0, y0, ".", color="0.6", ms=3)
ax.plot(xg, ftrue, color="k", lw=0.8, ls="--", label="真实函数")
ax.plot(xg, s0, color=C[1], lw=1.1, label="单棵树")
ax.plot(xg, b0, color=C[0], lw=1.3, label="bagging（B = %d）" % BB)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("(a) 一个训练集（N = %d）" % NB, fontsize=8.5)
ax.legend(fontsize=6.8, frameon=False, loc="upper left")
S = np.empty((RB, xg.size))
Bg = np.empty((RB, xg.size))
for r in range(RB):
    _, _, S[r], Bg[r] = one_set(rng)
ax = axs[1]
ax.plot(xg, S.var(0), color=C[1], lw=1.1, label="方差：单棵树")
ax.plot(xg, Bg.var(0), color=C[0], lw=1.3, label="方差：bagging")
ax.plot(xg, (S.mean(0) - ftrue) ** 2, color=C[1], lw=0.9, ls=":", label="偏倚$^2$：单棵树")
ax.plot(xg, (Bg.mean(0) - ftrue) ** 2, color=C[0], lw=0.9, ls=":", label="偏倚$^2$：bagging")
ax.set_xlabel("$x$")
ax.set_title("(b) %d 个训练集上的逐点方差与偏倚$^2$" % RB, fontsize=8.5)
ax.legend(fontsize=6.6, frameon=False, loc="upper right", bbox_to_anchor=(1.04, 1.0), handlelength=1.3)
ax.set_ylabel("方差 / 偏倚$^2$")
mse_s = ((S - ftrue) ** 2).mean()
mse_b = ((Bg - ftrue) ** 2).mean()
print("S11-bagging (b)：平均方差 单棵 %.4f bagging %.4f；平均偏倚^2 单棵 %.4f bagging %.4f；平均 MSE %.4f vs %.4f"
      % (S.var(0).mean(), Bg.var(0).mean(), ((S.mean(0) - ftrue) ** 2).mean(), ((Bg.mean(0) - ftrue) ** 2).mean(), mse_s, mse_b))
ax = axs[2]
cv = pd.read_csv(DATA / "S11_bagging_curve.csv")
ax.axhline(cv.single.iloc[0], color="k", lw=0.9, ls="--")
ax.text(200, cv.single.iloc[0] + 0.004, "单棵树 %.3f" % cv.single.iloc[0], ha="right", fontsize=7.5)
ax.plot(cv.B, cv.vote, color=C[1], lw=1.1, label="投票")
ax.plot(cv.B, cv.prob, color=C[2], lw=1.1, label="平均概率")
ax.axhline(0.2, color="0.5", lw=0.8, ls=":")
ax.text(200, 0.203, "贝叶斯 0.20", ha="right", fontsize=7.5, color="0.4")
ax.set_ylim(0.18, 0.33)
ax.set_xlabel("自助样本数 B")
ax.set_ylabel("测试错误率")
ax.set_title("(c) 图 8.10 的设定，50 个训练集平均", fontsize=8.5)
ax.legend(fontsize=7, frameon=False, loc="center right")
fig.tight_layout()
sp.save(fig, OUT / "S11-bagging")
plt.close(fig)

# ---- 5. S11-stacking ----
from itertools import combinations  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

pr = pd.read_csv(HERE.parent / "1_基础与线性方法" / "code" / "data" / "S03_prostate_std.csv")
feats = list(pr.columns[:8])
tr = pr[pr.train].reset_index(drop=True)
te = pr[~pr.train].reset_index(drop=True)
Xtr, ytr = tr[feats].values, tr.lpsa.values
Xte, yte = te[feats].values, te.lpsa.values
ntr, P = Xtr.shape
SUBS = {m: [list(c) for c in combinations(range(P), m)] for m in range(1, P + 1)}


def ols(X, y, cols):
    A = np.column_stack([np.ones(len(y)), X[:, cols]])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def best_subset(X, y, m):
    best = None
    for cols in SUBS[m]:
        b = ols(X, y, cols)
        rss = np.sum((y - np.column_stack([np.ones(len(y)), X[:, cols]]) @ b) ** 2)
        if best is None or rss < best[0]:
            best = (rss, cols, b)
    return best


def pred(X, cols, b):
    return np.column_stack([np.ones(len(X)), X[:, cols]]) @ b


Ftr = np.empty((ntr, P))
Fte = np.empty((len(yte), P))
rss = np.empty(P)
for m in range(1, P + 1):
    r, cols, b = best_subset(Xtr, ytr, m)
    Ftr[:, m - 1], Fte[:, m - 1], rss[m - 1] = pred(Xtr, cols, b), pred(Xte, cols, b), r
Floo = np.empty((ntr, P))           # 留一预测：去掉第 i 个观测后重新做大小为 m 的最优子集选择
for i in range(ntr):
    keep = np.arange(ntr) != i
    for m in range(1, P + 1):
        _, cols, b = best_subset(Xtr[keep], ytr[keep], m)
        Floo[i, m - 1] = pred(Xtr[i:i + 1], cols, b)[0]

w_train, *_ = np.linalg.lstsq(Ftr, ytr, rcond=None)           # 训练集上的线性回归（不加截距）
w_st_free, *_ = np.linalg.lstsq(Floo, ytr, rcond=None)         # (8.59)，不加约束
cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
res = minimize(lambda w: np.sum((ytr - Floo @ w) ** 2), np.full(P, 1 / P), bounds=[(0, None)] * P,
               constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 1000})
assert res.success, res.message
w_st = res.x
bic = ntr * np.log(rss / ntr) + np.log(ntr) * (np.arange(1, P + 1) + 1)
w_bic = np.exp(-(bic - bic.min()) / 2)
w_bic /= w_bic.sum()
loo_err = ((ytr[:, None] - Floo) ** 2).mean(0)
m_loo = int(np.argmin(loo_err)) + 1
methods = [("全模型（$m = 8$）", Fte[:, -1]), ("留一 CV 选一个（$m = %d$）" % m_loo, Fte[:, m_loo - 1]),
           ("BIC 加权平均", Fte @ w_bic), ("堆叠（非负、和为 1）", Fte @ w_st), ("堆叠（不加约束）", Fte @ w_st_free),
           ("委员会（等权）", Fte.mean(1))]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
mm = np.arange(1, P + 1)
wd = 0.27
ax.bar(mm - wd, w_train, wd, color="0.55", label="训练集上回归")
ax.bar(mm, w_st, wd, color=C[0], label="堆叠（非负、和为 1）")
ax.bar(mm + wd, w_bic, wd, color=C[1], label="BIC 权重")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(mm)
ax.set_xlabel("模型：大小为 $m$ 的最优子集")
ax.set_ylabel("权重")
ax.set_title("(a) 三种权重（prostate 训练集，N = %d）" % ntr, fontsize=8.5)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax = axs[1]
MCOL = ["0.55", "0.25", C[1], C[0], C[2], C[4]]   # 全模型（= 训练集上回归）、BIC、堆叠与 (a) 同色
errs = []
for k, (nm, f) in enumerate(methods):
    e = (yte - f) ** 2
    errs.append((nm, e.mean(), e.std(ddof=1) / np.sqrt(len(e))))
for k, (nm, mu, se) in enumerate(errs):
    ax.errorbar(mu, k, xerr=se, fmt="o", color=MCOL[k], ms=4, capsize=2, lw=0.9)
ax.set_yticks(range(len(errs)))
ax.set_yticklabels([e[0] for e in errs], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("测试集均方误差（N = %d，误差棒为 ±1 标准误）" % len(yte), fontsize=7.5)
ax.set_title("(b) 测试误差", fontsize=8.5)
fig.tight_layout()
sp.save(fig, OUT / "S11-stacking")
plt.close(fig)
print("S11-stacking：训练集回归权重", np.round(w_train, 3))
print("    堆叠（非负、和为 1）", np.round(w_st, 3), "；不加约束", np.round(w_st_free, 2))
print("    BIC 权重", np.round(w_bic, 3), "；留一 CV 误差最小的 m =", m_loo)
for nm, mu, se in errs:
    print("    %s：测试 MSE %.3f（标准误 %.3f）" % (nm.replace("$", ""), mu, se))
e_full = (yte - Fte[:, -1]) ** 2
for nm, f in methods[1:]:
    dlt = e_full - (yte - f) ** 2
    print("    全模型减去 %s：%.3f（配对标准误 %.3f）" % (nm.replace("$", ""), dlt.mean(), dlt.std(ddof=1) / np.sqrt(len(dlt))))
