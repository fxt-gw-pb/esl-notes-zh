"""第 2 章（2.3–2.4 节）补充图。先运行 code/ch2_mixture.R 生成 code/data/ch2_*.csv。
运行：python3 code/supfig_ch2.py（任意目录均可）"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
C_OR, C_BL = sp.ORANGE, sp.BLUE            # 原书的两个类别就叫 ORANGE、BLUE
CMAP = LinearSegmentedColormap.from_list("bo", [C_BL, "#FFFFFF", C_OR])

train = pd.read_csv(DATA / "ch2_train.csv")
means = pd.read_csv(DATA / "ch2_means.csv")
grid = pd.read_csv(DATA / "ch2_grid.csv")
px1, px2 = np.sort(grid.x1.unique()), np.sort(grid.x2.unique())
G = lambda col: grid[col].to_numpy().reshape(len(px2), len(px1))  # xnew 按 x1 先变化排列
EXTENT = [px1[0], px1[-1], px2[0], px2[-1]]


def style(ax):
    ax.set_xlim(EXTENT[:2]); ax.set_ylim(EXTENT[2:])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(sp.LIGHT)


# ---- 1. 模拟数据的生成方式：每类 10 个均值（2.3.3 节） ----
fig, ax = plt.subplots(figsize=(3.6, 3.0))
for cls, c, name in [(0, C_BL, "BLUE"), (1, C_OR, "ORANGE")]:
    t = train[train.y == cls]
    ax.scatter(t.x1, t.x2, s=9, facecolors="none", edgecolors=c, linewidths=0.6, alpha=0.55)
    mm = means[means.cls == cls]
    ax.scatter(mm.x1, mm.x2, s=46, marker="D", color=c, edgecolors=sp.INK, linewidths=0.5,
               label=f"{name} 类的 10 个均值 $m_k$")
    for _, r in mm.iterrows():   # 每个均值周围画出 N(m_k, I/5) 的 1 个标准差圆
        ax.add_patch(plt.Circle((r.x1, r.x2), np.sqrt(1 / 5), fill=False, color=c, lw=0.5, ls=":"))
ax.contour(px1, px2, G("prob"), levels=[0.5], colors=sp.PURPLE, linewidths=1.0, linestyles="--")
ax.plot([], [], color=sp.PURPLE, ls="--", lw=1.0, label="贝叶斯决策边界")
style(ax); ax.set_aspect("equal")
ax.legend(loc="lower left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
sp.save(fig, OUT / "ch2-mixture-means")

# ---- 2. 三种方法对同一个 E(Y|X=x) 的估计（2.4 节） ----
panels = [("prob", "真实的 $\\Pr(\\mathrm{ORANGE}\\mid x)$"), ("ls", "最小二乘 $x^T\\hat\\beta$"),
          ("knn15", "15 近邻平均"), ("knn1", "1 近邻")]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15))
for ax, (col, title) in zip(axes, panels):
    z = np.clip(G(col), 0, 1)
    im = ax.imshow(z, origin="lower", extent=EXTENT, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    ax.contour(px1, px2, G(col), levels=[0.5], colors=sp.INK, linewidths=0.8)
    if col != "prob":
        ax.contour(px1, px2, G("prob"), levels=[0.5], colors=sp.PURPLE, linewidths=0.8, linestyles="--")
    ax.set_title(title, fontweight="normal", fontsize=8)
    style(ax)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("估计的 ORANGE 概率", fontsize=7.5); cb.ax.tick_params(labelsize=7)
sp.save(fig, OUT / "ch2-fitted-prob")

# ---- 3. 换一组训练数据，边界变多少：偏倚与方差（2.3.3 节） ----
rng = np.random.default_rng(2026)
M = means[["x1", "x2"]].to_numpy()
XY = np.column_stack([grid.x1, grid.x2])


def draw_train(n=100):
    k = np.concatenate([rng.integers(0, 10, n), rng.integers(10, 20, n)])
    return M[k] + rng.normal(scale=np.sqrt(1 / 5), size=(2 * n, 2)), np.repeat([0, 1], n)


def fit_ls(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    return b[0] + XY @ b[1:]


def fit_knn(x, y, k):
    _, idx = cKDTree(x).query(XY, k=k)
    idx = idx.reshape(len(XY), -1)
    return y[idx].mean(axis=1)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
sets = [draw_train() for _ in range(5)]
cols = sp.ordinal(5, light=0.75, dark=0.15)
for ax, (title, f) in zip(axes, [("最小二乘", fit_ls), ("15 近邻", lambda x, y: fit_knn(x, y, 15)),
                                 ("1 近邻", lambda x, y: fit_knn(x, y, 1))]):
    for (x, y), c in zip(sets, cols):
        ax.contour(px1, px2, f(x, y).reshape(len(px2), len(px1)), levels=[0.5], colors=[c], linewidths=0.8)
    ax.contour(px1, px2, G("prob"), levels=[0.5], colors=sp.PURPLE, linewidths=1.1, linestyles="--")
    ax.set_title(title, fontweight="normal")
    style(ax)
axes[0].plot([], [], color=cols[2], lw=0.8, label="5 组训练数据各自的边界")
axes[0].plot([], [], color=sp.PURPLE, ls="--", lw=1.1, label="贝叶斯决策边界")
fig.legend(loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.subplots_adjust(bottom=0.13, wspace=0.06)
sp.save(fig, OUT / "ch2-boundary-variance")

# ---- 4. 平方损失与绝对损失：条件均值与条件中位数（式 2.18） ----
dist = stats.gamma(a=2, scale=1)               # 设某个 x 处 Y|X=x 服从右偏分布
y = np.linspace(0, 9, 600)
c = np.linspace(0, 5, 400)
ys = dist.rvs(size=200000, random_state=1)
sq = np.array([np.mean((ys - ci) ** 2) for ci in c])
ab = np.array([np.mean(np.abs(ys - ci)) for ci in c])
mean, med = dist.mean(), dist.median()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.4))
a1.plot(y, dist.pdf(y), color=sp.INK2)
a1.axvline(mean, color=sp.BLUE, ls="--", lw=1); a1.axvline(med, color=sp.VERMILLION, ls=":", lw=1.2)
a1.annotate(f"条件均值 {mean:.2f}", (mean, 0.24), xytext=(3.6, 0.26), color=sp.BLUE, fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color=sp.BLUE, lw=0.6))
a1.annotate(f"条件中位数 {med:.2f}", (med, 0.31), xytext=(3.6, 0.32), color=sp.VERMILLION, fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
a1.set_xlabel("$y$"); a1.set_ylabel("条件密度 $p(y\\mid x)$"); a1.set_title("（a）某个 $x$ 处 $Y$ 的条件分布", fontweight="normal")
a2.plot(c, sq, color=sp.BLUE, label="$\\mathrm{E}[(Y-c)^2\\mid X=x]$")
a2.plot(c, ab, color=sp.VERMILLION, label="$\\mathrm{E}[\\,|Y-c|\\,\\mid X=x]$")
a2.plot(c[np.argmin(sq)], sq.min(), "o", color=sp.BLUE, ms=4)
a2.plot(c[np.argmin(ab)], ab.min(), "o", color=sp.VERMILLION, ms=4)
a2.set_xlabel("预测值 $c$"); a2.set_ylabel("期望损失"); a2.set_ylim(0, 7.6)
a2.set_title("（b）两种损失下的最优预测", fontweight="normal"); a2.legend(fontsize=7.5, loc="upper center")
sp.save(fig, OUT / "ch2-mean-median")
print("done:", sorted(p.name for p in OUT.glob("ch2-*.pdf")))

# ---- 5. 同一个真实后验 p(x)，不同决策阈值（式 2.21–2.23 与延伸框） ----
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.scatter(train.x1, train.x2, s=8, facecolors="none",
           edgecolors=[C_OR if v == 1 else C_BL for v in train.y], linewidths=0.5, alpha=0.5)
P = G("prob")
styles = [(0.1, sp.VERMILLION, ":", "$p_t=0.1$"), (0.5, sp.PURPLE, "--", "$p_t=0.5$（贝叶斯分类器）"),
          (0.9, sp.GREEN, "-.", "$p_t=0.9$")]
for lev, c, ls, lab in styles:
    ax.contour(px1, px2, P, levels=[lev], colors=c, linewidths=1.1, linestyles=ls)
    ax.plot([], [], color=c, ls=ls, lw=1.1, label=lab)
style(ax); ax.set_aspect("equal")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7, handlelength=1.8,
          columnspacing=0.8, title="把 ORANGE 当作“病例”，$p(x)>p_t$ 时判为病例", title_fontsize=7)
sp.save(fig, OUT / "ch2-threshold")

# ---- 6. 情景 1：每类一个 Gaussian 时，误差曲线（与图 2.4 对照） ----
rng1 = np.random.default_rng(7)
ks = np.array([151, 101, 69, 45, 31, 21, 11, 7, 5, 3, 1])


def scen1(n):
    y = np.repeat([0, 1], n)
    mu = np.where(y[:, None] == 0, [1.0, 0.0], [0.0, 1.0])  # BLUE ~ N((1,0),I)，ORANGE ~ N((0,1),I)
    return mu + rng1.normal(size=(2 * n, 2)), y


xt1, yt1 = scen1(25000)
bayes1_emp = np.mean((xt1[:, 1] > xt1[:, 0]) != yt1)   # 贝叶斯规则：x2 > x1 判 ORANGE
R = 20
err_knn = np.zeros((R, len(ks))); err_ls = np.zeros(R)
for r in range(R):
    x1, y1 = scen1(100)
    X = np.column_stack([np.ones(200), x1]); b = np.linalg.solve(X.T @ X, X.T @ y1)
    err_ls[r] = np.mean(((b[0] + xt1 @ b[1:]) > 0.5) != yt1)
    _, idx = cKDTree(x1).query(xt1, k=ks.max())
    for j, k in enumerate(ks):
        err_knn[r, j] = np.mean((y1[idx[:, :k]].mean(axis=1) > 0.5) != yt1)
bayes1 = stats.norm.cdf(-np.sqrt(2) / 2)       # 两均值的马氏距离为 sqrt(2)
fig, ax = plt.subplots(figsize=(4.4, 2.7))
df = 200 / ks
ax.plot(df, err_knn.mean(axis=0), "-o", color=sp.ORANGE, ms=3, label="$k$ 近邻（测试误差）")
ax.plot(3, err_ls.mean(), "s", color=sp.BLUE, ms=6, label="最小二乘（测试误差）")
ax.axhline(bayes1, color=sp.PURPLE, lw=1, label=f"贝叶斯错误率 {bayes1:.3f}")
ax.set_xscale("log"); ax.set_xticks([2, 3, 5, 8, 12, 18, 29, 67, 200]); ax.set_xticklabels([2, 3, 5, 8, 12, 18, 29, 67, 200])
ax.minorticks_off()
ax.set_xlabel("自由度 $N/k$"); ax.set_ylabel("测试误差"); ax.legend(fontsize=7.5)
sp.save(fig, OUT / "ch2-scenario1")
print("scenario1: LS %.3f, kNN min %.3f at k=%d, k=1 %.3f, bayes %.3f (same test set %.3f)" % (
    err_ls.mean(), err_knn.mean(0).min(), ks[err_knn.mean(0).argmin()], err_knn.mean(0)[-1], bayes1, bayes1_emp))
print(dict(zip(ks.tolist(), np.round(err_knn.mean(0), 3).tolist())))
