"""S05（第 4 章）补充图。运行：python3 code/supfig_S05.py（任意目录均可，约 1 分钟）。
输出 figures/sup/S05-*.pdf/.png。数据 code/data/S05_*.csv 由 ElemStatLearn 导出（code/S05_tables.R 复现原书表 4.1–4.3）。"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as smapi
from scipy.stats import norm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
rng = np.random.default_rng(2025)
warnings.filterwarnings("ignore")


# ---- 1. 南非心脏病数据：单变量与多变量 logistic 回归的比值比（4.4.2 节，表 4.2） ----
sa = pd.read_csv(DATA / "S05_SAheart.csv")
sa["famhist"] = (sa["famhist"] == "Present").astype(float)
vars7 = ["sbp", "tobacco", "ldl", "famhist", "obesity", "alcohol", "age"]
sd = sa[vars7].std()
sd["famhist"] = 1.0                                  # 家族史是 0/1 变量，比较“有”与“无”


def or_ci(cols):
    X = smapi.add_constant(sa[cols])
    f = smapi.Logit(sa["chd"], X).fit(disp=0)
    b, se = f.params[cols] * sd[cols], f.bse[cols] * sd[cols]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)


uni = {v: [x[v] for x in or_ci([v])] for v in vars7}
mul = dict(zip(vars7, zip(*[x.values for x in or_ci(vars7)])))
labels = {"sbp": "收缩压 sbp", "tobacco": "累计吸烟量 tobacco", "ldl": "低密度脂蛋白 ldl",
          "famhist": "心脏病家族史 famhist", "obesity": "肥胖指数 obesity", "alcohol": "饮酒量 alcohol", "age": "年龄 age"}
fig, ax = plt.subplots(figsize=(5.6, 3.3))
for k, v in enumerate(vars7[::-1]):
    for (d, c, off, lab) in [(uni, sp.SKY, 0.16, "单变量（每次只放一个）"), (mul, sp.VERMILLION, -0.16, "多变量（7 个一起，表 4.2）")]:
        o, lo, hi = d[v]
        ax.plot([lo, hi], [k + off] * 2, color=c, lw=1.3)
        ax.plot([o], [k + off], "o", color=c, ms=4, label=lab if k == 0 else None)
ax.axvline(1, color=sp.CONTEXT, ls=":", lw=0.9)
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"])
ax.set_yticks(range(len(vars7)), [labels[v] for v in vars7[::-1]])
ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
ax.set_xlabel("比值比及 95% 置信区间（连续变量按增加 1 个标准差；famhist 为有 vs 无）")
ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
sp.save(fig, OUT / "S05-saheart-forest")
print("单变量 OR：", {v: round(uni[v][0], 2) for v in vars7})
print("多变量 OR：", {v: round(mul[v][0], 2) for v in vars7})


# ---- 2. LDA 与 logistic 回归：Gaussian 假设成立时与有远处离群点时（4.4.5 节） ----
mu1, mu2 = np.array([-1.0, 0.0]), np.array([1.0, 0.0])        # 两类均值相距 2，协方差为单位阵
bayes = norm.cdf(-1.0)                                         # 贝叶斯错误率 Φ(−Δ/2) = 0.159


def true_err(w, b):
    """线性规则“w^T x + b > 0 判为第 2 类”在真实分布（各类先验 1/2）下的错误率。"""
    s = np.linalg.norm(w)
    return 0.5 * norm.cdf((w @ mu1 + b) / s) + 0.5 * norm.cdf(-(w @ mu2 + b) / s)


def one_run(n, frac_out):
    X1 = rng.normal(size=(n, 2)) + mu1
    X2 = rng.normal(size=(n, 2)) + mu2
    m = int(round(frac_out * n))
    if m:                                       # 第 1 类里一部分点远在“正确”一侧，离决策边界很远
        X1[:m] = mu1 + np.array([-8.0, 6.0]) + rng.normal(scale=0.5, size=(m, 2))
    X = np.vstack([X1, X2]); y = np.r_[np.zeros(n), np.ones(n)]
    lda = LinearDiscriminantAnalysis().fit(X, y)
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
    return [true_err(f.coef_[0], f.intercept_[0]) - bayes for f in (lda, lr)]


ns = [15, 25, 50, 100, 200, 500]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=False)
for ax, frac, title in [(axes[0], 0.0, "两类都是同协方差的 Gaussian（LDA 的假设成立）"),
                        (axes[1], 0.05, "第 1 类混入 5% 远在正确一侧的离群点")]:
    res = np.array([[one_run(n, frac) for _ in range(400)] for n in ns])   # 形状 (len(ns), 400, 2)
    for j, (c, lab) in enumerate([(sp.BLUE, "LDA"), (sp.ORANGE, "logistic 回归")]):
        ax.plot(ns, res[:, :, j].mean(1), "o-", color=c, ms=3.5, label=lab)
    ax.set_xscale("log"); ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("每类训练样本量 $n$"); ax.set_title(title, fontsize=7.5)
    ax.set_ylim(bottom=0)
    if frac == 0.0:
        r = res[:, :, 1].mean(1) / res[:, :, 0].mean(1)
        print("假设成立时 logistic / LDA 的超额错误率之比：", np.round(r, 2))
    else:
        print("有离群点时的超额错误率（LDA, logistic）：", np.round(res.mean(1), 3).tolist())
axes[0].set_ylabel("超额错误率（测试错误率减贝叶斯错误率）")
axes[0].legend(fontsize=7)
sp.save(fig, OUT / "S05-lda-vs-logistic")


# ---- 3 与 4 共用：两类、共同协方差斜着的二维 Gaussian 数据（4.3 节的设定） ----
Sig = np.array([[1.0, 0.85], [0.85, 1.0]])
m1, m2 = np.array([0.0, 0.0]), np.array([1.2, 0.3])
n = 150
A = rng.multivariate_normal(m1, Sig, n); Bc = rng.multivariate_normal(m2, Sig, n)
mh1, mh2 = A.mean(0), Bc.mean(0)
W = (np.cov(A.T) * (n - 1) + np.cov(Bc.T) * (n - 1)) / (2 * n - 2)       # 合并的类内协方差 Σ̂
X = np.vstack([A, Bc])


# ---- 3. Fisher 准则随投影方向的变化（4.3.3 节，图 4.9 背后） ----
th = np.linspace(0, np.pi, 721)
D = np.c_[np.cos(th), np.sin(th)]                                        # 单位方向 a(θ)
d = mh2 - mh1
ratio = (D @ d) ** 2 / np.einsum("ij,jk,ik->i", D, W, D)                  # a^T B a / a^T W a（两类时 B ∝ d d^T）
ang = lambda v: np.mod(np.arctan2(v[1], v[0]), np.pi)
evals, evecs = np.linalg.eigh(np.cov(X.T))
dirs = [("第一主成分方向", ang(evecs[:, -1]), sp.GREEN),
        ("两类均值连线", ang(d), sp.ORANGE),
        ("Fisher 判别方向 $\\hat\\Sigma^{-1}(\\hat\\mu_2-\\hat\\mu_1)$", ang(np.linalg.solve(W, d)), sp.VERMILLION)]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax = axes[0]
ax.scatter(*A.T, s=5, color=sp.BLUE, alpha=0.5, lw=0); ax.scatter(*Bc.T, s=5, color=sp.SKY, alpha=0.5, lw=0)
c0 = X.mean(0)
for lab, a, c in dirs:
    v = np.array([np.cos(a), np.sin(a)])
    ax.plot(*np.c_[c0 - 3 * v, c0 + 3 * v], color=c, lw=1.3)
ax.set_aspect("equal"); ax.set_xlim(-3, 4); ax.set_ylim(-3, 3.5); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("两类数据与三个候选方向", fontsize=7.5)
ax = axes[1]
ax.plot(np.degrees(th), ratio / ratio.max(), color=sp.INK, lw=1.1)
for lab, a, c in dirs:
    r = ((np.array([np.cos(a), np.sin(a)]) @ d) ** 2 / (np.array([np.cos(a), np.sin(a)]) @ W @ np.array([np.cos(a), np.sin(a)]))) / ratio.max()
    ax.plot([np.degrees(a)], [r], "o", color=c, ms=5, label=f"{lab}：{r:.2f}")
ax.set_xlabel("投影方向的角度（度）"); ax.set_ylabel("类间方差 ÷ 类内方差（以最大值为 1）")
ax.set_xlim(0, 180); ax.set_ylim(0, 1.08); ax.legend(fontsize=6.5, loc="upper right")
sp.save(fig, OUT / "S05-fisher-direction")
print("三个方向的相对 Fisher 准则：", [round(float(((np.array([np.cos(a), np.sin(a)]) @ d) ** 2 / (np.array([np.cos(a), np.sin(a)]) @ W @ np.array([np.cos(a), np.sin(a)]))) / ratio.max()), 2) for _, a, _ in dirs])


# ---- 4. 球化（4.3.2 节）：先旋转 U^T，再按 D^{-1/2} 缩放，LDA 就成了“离哪个均值近判给哪类” ----
evals, U = np.linalg.eigh(W)                                             # Σ̂ = U D U^T
steps = [("原始坐标\nLDA 边界不是均值连线的中垂线", np.eye(2)),
         ("第 1 步：旋转 $U^T x$\n坐标轴对齐椭圆的主轴", U.T),
         ("第 2 步：再乘 $D^{-1/2}$\n类内协方差成单位阵，边界成了中垂线", np.diag(evals ** -0.5) @ U.T)]
w_lda = np.linalg.solve(W, mh2 - mh1); b_lda = -w_lda @ (mh1 + mh2) / 2   # 等先验时的 LDA 边界
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5))
for ax, (title, T) in zip(axes, steps):
    a_, b_ = A @ T.T, Bc @ T.T
    ax.scatter(*a_.T, s=4, color=sp.BLUE, alpha=0.45, lw=0); ax.scatter(*b_.T, s=4, color=sp.SKY, alpha=0.45, lw=0)
    p1, p2 = T @ mh1, T @ mh2
    ax.plot(*np.c_[p1, p2], color=sp.INK, lw=1.0, ls="--"); ax.plot(*p1, "o", color=sp.INK, ms=4); ax.plot(*p2, "o", color=sp.INK, ms=4)
    wt = np.linalg.solve(T.T, w_lda)                                     # 变换后坐标里的同一条边界：wt^T z + b = 0
    lim = np.r_[a_, b_]; lo, hi = lim.min(0) - 0.3, lim.max(0) + 0.3
    if abs(wt[1]) > abs(wt[0]):
        xs = np.linspace(lo[0], hi[0], 2); ax.plot(xs, -(b_lda + wt[0] * xs) / wt[1], color=sp.VERMILLION, lw=1.3)
    else:
        ys = np.linspace(lo[1], hi[1], 2); ax.plot(-(b_lda + wt[1] * ys) / wt[0], ys, color=sp.VERMILLION, lw=1.3)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7)
sp.save(fig, OUT / "S05-sphering")
print("done")
