"""S04（第 3 章 3.5–3.9 节）补充图。先运行 Rscript code/S04_prostate.R 生成 code/data/S04_prostate_train.csv。
运行：python3 code/supfig_S04.py（任意目录均可）"""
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

# prostate 训练集：8 个输入按全部 97 例标准化（与表 3.2、表 3.3 一致），再按训练集中心化
df = pd.read_csv(DATA / "S04_prostate_train.csv")
NAMES = list(df.columns[:8])
X = df[NAMES].to_numpy()
X = X - X.mean(0)
y = df.lpsa.to_numpy() - df.lpsa.mean()
U, d, Vt = np.linalg.svd(X, full_matrices=False)
b_ls = np.linalg.lstsq(X, y, rcond=None)[0]


def soft(t, lam):
    return np.sign(t) * np.maximum(np.abs(t) - lam, 0.0)


def pls_beta(X, y, M):
    """算法 3.3：偏最小二乘，返回 M 个方向时的系数 beta^pls(M)。"""
    Xm, yhat = X.copy(), np.zeros_like(y)
    for _ in range(M):
        z = Xm @ (Xm.T @ y)                        # z_m = sum_j phi_mj x_j^(m-1)
        yhat = yhat + (z @ y) / (z @ z) * z
        Xm = Xm - np.outer(z, (z @ Xm) / (z @ z))  # 各 x_j 对 z_m 正交化
    return np.linalg.lstsq(X, yhat, rcond=None)[0]


# ---- 1. 把 PLS 也放进图 3.17：各主成分方向上的“收缩因子” ----
def factors(beta):                               # 系数在主成分方向 v_j 上的坐标，除以最小二乘的
    return (Vt @ beta) / (Vt @ b_ls)


lam5 = 24.0                                      # df(lambda) = 5，见 code/S04_prostate.R
ridge = d**2 / (d**2 + lam5)
pcr = np.r_[np.ones(7), 0.0]
f_pls = {M: factors(pls_beta(X, y, M)) for M in (1, 2, 3)}
assert np.allclose(np.round(pls_beta(X, y, 2), 3),
                   [0.419, 0.345, -0.026, 0.220, 0.243, 0.078, 0.011, 0.084], atol=1.5e-3)  # 表 3.3
idx = np.arange(1, 9)
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.axhline(1, color=sp.CONTEXT, lw=0.6, ls=":")
ax.plot(idx, ridge, "-o", ms=3, color=sp.SKY, label="岭回归（df = 5）")
ax.plot(idx, pcr, "-D", color=sp.ORANGE, lw=1.0, ms=3, label="主成分回归（M = 7）")
ax.plot(idx, f_pls[1], "--", lw=0.9, color=sp.PURPLE, alpha=0.6, label="偏最小二乘（M = 1）")
ax.plot(idx, f_pls[2], "-s", ms=3.2, color=sp.BLUE, label="偏最小二乘（M = 2）")
ax.annotate(f"{f_pls[2][1]:.2f}", (2, f_pls[2][1]), xytext=(6, 2), textcoords="offset points",
            color=sp.BLUE, fontsize=7.5)
ax.set_xlabel("主成分序号 $j$（$d_j$ 从大到小）")
ax.set_ylabel("收缩因子")
ax.set_ylim(-0.05, 1.75)
ax.set_xticks(idx)
ax.legend(loc="upper right", fontsize=7, ncol=2, columnspacing=1.0)
sp.save(fig, OUT / "S04-pls-factors")


# ---- 2. LAR、lasso、FS_0 三条路径何时不同（3.8.1 节；图 3.19 的 prostate 数据恰好三者相同） ----
from sklearn.linear_model import lars_path  # noqa: E402


def fs_eps(X, y, eps, maxit=200000):
    """算法 3.4（输入为单位范数）。同一变量刚加 eps、下一步又减回时（开始来回振荡）停止。"""
    G, c = X.T @ X, X.T @ y
    beta, path, last = np.zeros(X.shape[1]), [np.zeros(X.shape[1])], None
    for _ in range(maxit):
        j = np.argmax(np.abs(c)); dlt = eps * np.sign(c[j])
        if last == (j, -dlt):
            break
        last = (j, dlt); beta[j] += dlt; c -= dlt * G[:, j]
        path.append(beta.copy())
    return np.array(path)


def arclen(P):                                   # 沿路径累计的 L1 弧长
    return np.r_[0, np.cumsum(np.abs(np.diff(P, axis=0)).sum(1))]


# 模拟数据：N = 40，p = 4 个相关输入（中心化、单位范数），种子是按“三条路径差别最大”挑的
rng = np.random.default_rng(99)
A = rng.normal(size=(4, 4)); Lc = np.linalg.cholesky(A @ A.T + 0.3 * np.eye(4))
Xs = rng.normal(size=(40, 4)) @ Lc.T; Xs -= Xs.mean(0); Xs /= np.linalg.norm(Xs, axis=0)
bs = rng.normal(size=4) * 3; ys = Xs @ bs + rng.normal(size=40) * 0.5; ys -= ys.mean()
P_lar = lars_path(Xs, ys, method="lar")[2].T
P_las = lars_path(Xs, ys, method="lasso")[2].T
P_fs0 = fs_eps(Xs, ys, 1e-3)                     # eps = 0.001 的 FS_eps，近似 FS_0
P_fs = fs_eps(Xs, ys, 0.25)
assert np.allclose(P_lar[-1], P_las[-1]) and np.allclose(P_fs0[-1], P_las[-1], atol=5e-3)
cols4 = [sp.BLUE, sp.VERMILLION, sp.GREEN, sp.ORANGE]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
titles = ["LAR（算法 3.2）", "lasso（算法 3.2a）", r"FS$_0$（算法 3.2b）与 FS$_\varepsilon$"]
for ax, P, t in zip(axes, (P_lar, P_las, P_fs0), titles):
    a = arclen(P)
    for j in range(4):
        ax.plot(a, P[:, j], color=cols4[j], lw=1.7 if j == 1 else 1.0,
                label=f"$X_{j + 1}$")
    ax.axhline(0, color=sp.INK2, lw=0.5)
    ax.set_title(t, fontsize=8.5); ax.set_xlabel("系数的 $L_1$ 弧长")
a = arclen(P_fs)
for j in range(4):
    axes[2].plot(a, P_fs[:, j], color=cols4[j], lw=0.6, alpha=0.6, drawstyle="steps-post")
axes[0].set_ylabel("系数")
axes[0].legend(loc="lower left", fontsize=7, ncol=2, handlelength=1.2, columnspacing=0.8)
axes[2].annotate(r"细阶梯：$\varepsilon = 0.25$", (0.03, 0.97), xycoords="axes fraction",
                 ha="left", va="top", fontsize=7, color=sp.INK2)
sp.save(fig, OUT / "S04-lar-lasso-fs0")


# ---- 2b. Curds and Whey 的收缩因子（3.7 节，式 (3.73)） ----
cgrid = np.linspace(0, 1, 401)
fig, ax = plt.subplots(figsize=(3.6, 2.5))
ax.axhline(1, color=sp.CONTEXT, lw=0.7, ls=":")
for r, c in zip((0.02, 0.1, 0.3, 1.0), sp.ordinal(4, light=0.75, dark=0.1)):
    ax.plot(cgrid, cgrid**2 / (cgrid**2 + r * (1 - cgrid**2)), color=c, lw=1.4, label=f"$p/N = {r}$")
ax.set_xlabel("典型相关系数 $c_m$"); ax.set_ylabel(r"收缩因子 $\lambda_m$")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.legend(loc="lower right", fontsize=7)
sp.save(fig, OUT / "S04-curds-whey")


# ---- 3. 坐标下降：两个输入时的迭代轨迹（3.8.6 节，式 (3.84)） ----
def cd_path(rho, b=(4.0, 2.0), lam=1.0, sweeps=400):
    """标准化（单位范数）的两个输入，相关系数 rho，最小二乘解为 b。"""
    C = np.array([[1, rho], [rho, 1]]); c = C @ np.array(b)   # c = X^T y
    beta = np.zeros(2); pts = [beta.copy()]
    for _ in range(sweeps):
        for j in (0, 1):
            k = 1 - j
            beta[j] = soft(c[j] - rho * beta[k], lam)          # 偏残差对 x_j 的系数再软阈值
            pts.append(beta.copy())
    return np.array(pts), C, c


fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, rho in zip(axes, (0.5, 0.95)):
    pts, C, c = cd_path(rho)
    g1, g2 = np.meshgrid(np.linspace(-0.5, 5, 300), np.linspace(-1, 3.5, 300))
    B = np.stack([g1, g2], -1)
    R = 0.5 * np.einsum("...i,ij,...j->...", B, C, B) - B @ c + 1.0 * np.abs(B).sum(-1)
    lv = R.min() + np.array([0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5])
    ax.contour(g1, g2, R, levels=lv, colors=sp.CONTEXT, linewidths=0.5, linestyles="solid")
    # 精确的 lasso 解：两个系数都为正时，由驻点条件 C beta = c - lam * 1 解出（再核对符号）
    sol = np.linalg.solve(C, c - 1.0)
    assert (sol > 0).all() and np.linalg.norm(pts[-1] - sol) < 1e-10
    n_conv = int(np.argmax(np.linalg.norm(pts - sol, axis=1) < 1e-3))
    print(f"坐标下降 rho = {rho}：lasso 解 {np.round(sol, 3)}，{(n_conv + 1) // 2} 轮后误差 < 0.001")
    show = pts[: max(n_conv + 1, 3)]
    ax.plot(show[:, 0], show[:, 1], "-", color=sp.BLUE, lw=0.9)
    ax.plot(show[:, 0], show[:, 1], "o", color=sp.BLUE, ms=2.2)
    ax.plot(*sol, "*", color=sp.VERMILLION, ms=8, label=f"lasso 解（$\\lambda=1$）")
    ax.plot(4, 2, "x", color=sp.INK, ms=5, label="最小二乘解")
    ax.set_title(f"$\\rho = {rho}$：{(n_conv + 1) // 2} 轮后误差 < 0.001", fontsize=8.5)
    ax.set_xlabel(r"$\beta_1$"); ax.set_ylabel(r"$\beta_2$")
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 5); ax.set_ylim(-1, 3.5)
axes[0].legend(loc="lower right", fontsize=7)
sp.save(fig, OUT / "S04-coord-descent")


# ---- 4. 正交设计下三种罚的阈值函数（3.8.5 节，图 3.20 的三种罚） ----
z = np.linspace(-6, 6, 1201)
lam, a, nu = 1.0, 4.0, 0.5


def scad_rule(z):                                # Fan 和 Li（2001）的显式解，a > 2
    az = np.abs(z)
    out = np.where(az <= 2 * lam, soft(z, lam),
                   np.where(az <= a * lam, ((a - 1) * z - np.sign(z) * a * lam) / (a - 2), z))
    return out


def numeric_rule(z, pen):                        # 逐个 z 在细网格上求 0.5(z-t)^2 + pen(t) 的全局最小
    t = np.linspace(-7, 7, 14001)
    P = pen(t)
    return np.array([t[np.argmin(0.5 * (zz - t) ** 2 + P)] for zz in z])


def scad_pen(t):                                 # 由式 (3.82) 积分得到的 SCAD 罚
    at = np.abs(t)
    return np.where(at <= lam, lam * at,
                    np.where(at <= a * lam, (2 * a * lam * at - at**2 - lam**2) / (2 * (a - 1)),
                             (a + 1) * lam**2 / 2))


assert np.allclose(scad_rule(z), numeric_rule(z, scad_pen), atol=2e-3)
rules = [(soft(z, lam), r"lasso：$|\beta|$"), (scad_rule(z), r"SCAD（$\lambda=1,\ a=4$）"),
         (numeric_rule(z, lambda t: np.abs(t) ** (1 - nu)), r"$|\beta|^{1-\nu}$（$\nu=1/2$）")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
for ax, (est, title) in zip(axes, rules):
    ax.plot(z, z, color=sp.CONTEXT, lw=0.7, ls=":")
    jump = np.where(np.abs(np.diff(est)) > 0.1)[0]
    seg = np.split(np.arange(len(z)), jump + 1)
    for s in seg:
        ax.plot(z[s], est[s], color=sp.VERMILLION, lw=1.4)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(r"最小二乘估计 $\hat\beta_j$")
axes[0].set_ylabel(r"惩罚后的估计 $\tilde\beta_j$")
sp.save(fig, OUT / "S04-threshold-rules")

print("PLS 收缩因子（M = 2）：", np.round(f_pls[2], 2))
print("模拟例相关矩阵：\n", np.round(Xs.T @ Xs, 2))
for rho in (0.5, 0.95):
    pts, *_ = cd_path(rho)
    print("坐标下降 rho =", rho, "lasso 解", np.round(pts[-1], 3))


# ---- 5. 只换一种随机分折，交叉验证选出的模型就不同（章末延伸框） ----
from scipy.optimize import brentq  # noqa: E402
from sklearn.linear_model import lasso_path as sk_lasso_path  # noqa: E402

X0, y0 = df[NAMES].to_numpy(), df.lpsa.to_numpy()      # 未中心化，每折内部再中心化
N0 = len(y0)
dgrid = np.arange(0, 9)                                # 与图 3.7 一样，df 取整数 0, 1, ..., 8
lam_grid = [1e9 if k == 0 else (0.0 if k == 8 else
            brentq(lambda l, k=k: (d**2 / (d**2 + l)).sum() - k, 0, 1e9)) for k in dgrid]
amax = np.max(np.abs((X0 - X0.mean(0)).T @ (y0 - y0.mean()))) / N0
agrid = amax * np.logspace(0, -3, 60)                   # sklearn 的 lasso：(1/2N)RSS + alpha*L1


def one_se(err):
    m = err.mean(0); se = err.std(0, ddof=1) / np.sqrt(err.shape[0])
    i = np.argmin(m)
    return i, np.where(m <= m[i] + se[i])[0]


rng = np.random.default_rng(2024)
ridge_min, ridge_1se, lasso_k = [], [], []
for _ in range(200):
    folds = rng.permutation(np.arange(N0) % 10)
    er = np.zeros((10, len(dgrid))); el = np.zeros((10, len(agrid)))
    for f in range(10):
        tr, te = folds != f, folds == f
        mx, my = X0[tr].mean(0), y0[tr].mean()
        Uf, df_, Vtf = np.linalg.svd(X0[tr] - mx, full_matrices=False)
        uy = Uf.T @ (y0[tr] - my)
        for i, l in enumerate(lam_grid):
            b = Vtf.T @ (df_ / (df_**2 + l) * uy)
            er[f, i] = np.mean((y0[te] - my - (X0[te] - mx) @ b) ** 2)
        _, coefs, _ = sk_lasso_path(X0[tr] - mx, y0[tr] - my, alphas=agrid)
        el[f] = ((y0[te] - my)[:, None] - (X0[te] - mx) @ coefs).__pow__(2).mean(0)
    i, ok = one_se(er); ridge_min.append(dgrid[i]); ridge_1se.append(dgrid[ok.min()])
    i, ok = one_se(el)                                   # 一倍标准误规则：取最大的 alpha（最简单的模型）
    _, cf, _ = sk_lasso_path(X0 - X0.mean(0), y0 - y0.mean(), alphas=agrid[[ok.min()]])
    lasso_k.append(int((np.abs(cf[:, 0]) > 1e-10).sum()))
ridge_min, ridge_1se, lasso_k = map(np.array, (ridge_min, ridge_1se, lasso_k))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
for vals, off, c, lab in ((ridge_1se, -0.18, sp.BLUE, "一倍标准误规则"), (ridge_min, 0.18, sp.ORANGE, "CV 误差最小")):
    kk, cc = np.unique(vals, return_counts=True)
    axes[0].bar(kk + off, cc, width=0.36, color=c, label=lab)
axes[0].set_xticks(range(0, 9))
axes[0].annotate("图 3.7 选的\ndf = 5", (5 - 0.18, int((ridge_1se == 5).sum())), xytext=(5, 205), ha="center", fontsize=7,
                 arrowprops=dict(arrowstyle="->", color=sp.INK, lw=0.6))
axes[0].set_xlabel(r"岭回归选出的 df$(\lambda)$"); axes[0].set_ylabel("分折方式数（共 200 种）")
axes[0].legend(loc="upper left", fontsize=7)
ks, cnt = np.unique(lasso_k, return_counts=True)
axes[1].bar(ks, cnt, width=0.6, color=sp.BLUE)
axes[1].annotate("表 3.3 的\nlasso 选 4 个", (4, int((lasso_k == 4).sum())), xytext=(4, 100), ha="center", fontsize=7,
                 arrowprops=dict(arrowstyle="->", color=sp.INK, lw=0.6))
axes[1].set_xticks(range(0, 9))
axes[1].set_xlabel("lasso（一倍标准误规则）选入的变量数")
sp.save(fig, OUT / "S04-cv-variability")
print("岭回归 1SE df：中位数", np.median(ridge_1se), "范围", ridge_1se.min(), ridge_1se.max(),
      "；CV 最小 df：中位数", np.median(ridge_min), "范围", ridge_min.min(), ridge_min.max())
print("lasso 变量数分布：", dict(zip(ks.tolist(), cnt.tolist())))
print("岭回归 1SE df 分布：", dict(zip(*[a.tolist() for a in np.unique(ridge_1se, return_counts=True)])),
      "；CV 最小 df 分布：", dict(zip(*[a.tolist() for a in np.unique(ridge_min, return_counts=True)])))
