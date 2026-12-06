"""S09（第 5 章 5.6–5.8 节）补充图。运行：python3 code/supfig_S09.py（任意目录均可，几秒）。
输出 figures/sup/S09-*.pdf/.png。数据：code/data/S09_saheart.csv（由 code/S09_supfig_data.R 导出）、S08_bone.csv。
平滑样条沿用 supfig_S08.py 的 Reinsch 形式；非参数 logistic 回归按式 (5.31)–(5.33) 手写惩罚 IRLS，
每一步就是对工作响应 z 做一次加权平滑样条 f = (W + lambda K)^{-1} W z（重复的 x 合并，W 取各点权重之和）。"""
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


def reinsch_K(t):
    """自然三次样条的罚矩阵 K（f^T K f = ∫ f''^2），t 为严格递增的结点（同 supfig_S08.py）。"""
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


def bisect_log(fun, target, lo=-12.0, hi=12.0):
    """fun(lam) 随 lam 单调下降；返回使 fun = target 的 lam。"""
    mid = 0.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if fun(10 ** mid) > target:
            lo = mid
        else:
            hi = mid
    return 10 ** mid


def natural_eval(t, f, xx):
    """过 (t, f) 的自然三次样条插值；边界外按端点斜率线性外推（平滑样条在数据外本来就是直线）。"""
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(t, f, bc_type="natural")
    out = cs(np.clip(xx, t[0], t[-1]))
    d0, d1 = cs(t[0], 1), cs(t[-1], 1)
    out = np.where(xx < t[0], f[0] + d0 * (xx - t[0]), out)
    return np.where(xx > t[-1], f[-1] + d1 * (xx - t[-1]), out)


sah = pd.read_csv(DATA / "S09_saheart.csv")


# ---- 1. 5.6 节：非参数 logistic 回归 = 反复做加权平滑样条 ----
def logistic_ss(t, n, s, lam, iters=100):
    """t 为不同的 x，n 为各点例数，s 为各点病例数。返回 f、权重 W、工作响应 z、迭代次数、df。"""
    K = reinsch_K((t - t.min()) / (t.max() - t.min()))
    pbar = s.sum() / n.sum()
    f = np.full(len(t), np.log(pbar / (1 - pbar)))
    it = 0
    for it in range(1, iters + 1):
        p = 1 / (1 + np.exp(-f))
        W = n * p * (1 - p)
        z = f + (s - n * p) / W
        fnew = np.linalg.solve(np.diag(W) + lam * K, W * z)
        done = np.max(np.abs(fnew - f)) < 1e-8
        f = fnew
        if done:
            break
    p = 1 / (1 + np.exp(-f))
    W = n * p * (1 - p)
    z = f + (s - n * p) / W
    df = np.trace(np.linalg.solve(np.diag(W) + lam * K, np.diag(W)))
    return f, W, z, it, df


g = sah.groupby("sbp").chd.agg(["count", "sum"]).reset_index()
t, n, s = g.sbp.values.astype(float), g["count"].values.astype(float), g["sum"].values.astype(float)
fits = {}
for df_target in [2.5, 4, 8]:
    lam = bisect_log(lambda L: logistic_ss(t, n, s, L)[4], df_target)
    fits[df_target] = (lam,) + logistic_ss(t, n, s, lam)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8))
cols = {2.5: sp.BLUE, 4: sp.VERMILLION, 8: sp.GREEN}
# 左：概率尺度，叠分组的实际患病比例
bins = np.quantile(sah.sbp, np.linspace(0, 1, 9))
idx = np.clip(np.digitize(sah.sbp, bins[1:-1]), 0, 7)
grp = pd.DataFrame({"b": idx, "x": sah.sbp, "y": sah.chd}).groupby("b").agg(x=("x", "mean"), y=("y", "mean"), m=("y", "size"))
a1.plot(grp.x, grp.y, "o", color=sp.INK2, ms=4, label="按八分位分组的实际比例")
for d, (lam, f, W, z, it, df) in fits.items():
    a1.plot(t, 1 / (1 + np.exp(-f)), color=cols[d], lw=1.4, label=f"df = {df:.1f}")
a1.set_xlabel("收缩压 sbp（mmHg）")
a1.set_ylabel("冠心病的拟合概率")
a1.set_ylim(0, 1)
a1.legend(frameon=False, fontsize=7, loc="upper left")
a1.set_title("不同平滑程度的拟合", fontsize=8)
# 右：df = 4 收敛时的工作响应 z（点的面积正比于权重 W）与拟合 f
lam, f, W, z, it, df = fits[4]
a2.scatter(t, z, s=6 + 60 * W / W.max(), color=sp.SKY, alpha=0.7, edgecolor="none", label="工作响应 z（点越大权重越大）")
a2.plot(t, f, color=sp.VERMILLION, lw=1.6, label="对 z 的加权平滑样条 = 拟合的 logit")
a2.set_ylim(-4, 3)
a2.set_xlabel("收缩压 sbp（mmHg）")
a2.set_ylabel("logit 尺度")
a2.legend(frameon=False, fontsize=7, loc="lower right")
a2.set_title(f"式 (5.34)：收敛时（df = 4，迭代 {it} 次）", fontsize=8)
fig.tight_layout(w_pad=1.4)
sp.save(fig, OUT / "S09-logistic-ss")
zout = (z < -4) | (z > 3)
for d, (lam, f, W, z, it, df) in fits.items():
    pr = np.interp([110, 140, 180], t, 1 / (1 + np.exp(-f)))
    print(f"[1] df={df:.2f}（目标 {d}）：lambda([0,1] 尺度) = {lam:.3g}，迭代 {it} 次；sbp 110/140/180 的概率 {np.round(pr, 3).tolist()}")
print(f"[1] 不同 sbp 取值 {len(t)} 个；右图 z 超出纵轴范围的点 {zout.sum()} 个")


# ---- 2. 5.8.2 节：Gaussian 核与平滑样条的收缩谱（同为 df = 6） ----
bone = pd.read_csv(DATA / "S08_bone.csv")
ages = np.unique(bone[bone.gender == "male"].age.values)
x01 = (ages - ages.min()) / (ages.max() - ages.min())
N = len(x01)
dK, _ = np.linalg.eigh(reinsch_K(x01))
dK = np.clip(np.sort(dK), 0, None)
lam_ss = bisect_log(lambda L: (1 / (1 + L * dK)).sum(), 6)
rho_ss = 1 / (1 + lam_ss * dK)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
kk = np.arange(1, 21)
a1.plot(kk, rho_ss[:20], "o-", color=sp.INK2, ms=3, lw=1.2, label="平滑样条")
a2.plot(np.arange(3, 31), np.log10(dK[2] / dK[2:30]), "o-", color=sp.INK2, ms=2.5, lw=1, label="平滑样条：$d_3/d_k$")
info = []
for nu, col in [(1, sp.BLUE), (10, sp.VERMILLION), (100, sp.GREEN)]:
    Kg = np.exp(-nu * (x01[:, None] - x01[None, :]) ** 2)
    gam = np.clip(np.sort(np.linalg.eigvalsh(Kg))[::-1], 1e-300, None)
    lam = bisect_log(lambda L: (gam / (gam + L)).sum(), 6)
    rho = gam / (gam + lam)
    a1.plot(kk, rho[:20], "o-", color=col, ms=3, lw=1.2, label=f"Gaussian 核，$\\nu$ = {nu}")
    a2.plot(np.arange(1, 31), np.maximum(np.log10(gam[:30] / gam[0]), -16), "o-", color=col, ms=2.5, lw=1, label=f"$\\nu$ = {nu}：$\\gamma_k/\\gamma_1$")
    info.append((nu, lam, rho[:9]))
a1.set_xlabel("特征向量序号 k")
a1.set_ylabel("收缩因子")
a1.set_ylim(-0.05, 1.1)
a1.set_xticks([1, 5, 10, 15, 20])
a1.legend(frameon=False, fontsize=7, loc="upper right")
a1.set_title("都取 df = 6：各方向保留多少", fontsize=8)
a2.set_ylim(-16, 0.8)
a2.set_xlabel("特征向量序号 k")
a2.set_ylabel("$\\gamma_k/\\gamma_1$ 的常用对数")
a2.set_xlim(0, 37)
for xy, s, c, ha in [((30.6, -5.2), "平滑样条", sp.INK2, "left"), ((30.6, -7.7), "$\\nu$ = 100", sp.GREEN, "left"),
                     ((15.5, -10.0), "$\\nu$ = 10", sp.VERMILLION, "left"), ((10.6, -13.6), "$\\nu$ = 1", sp.BLUE, "left")]:
    a2.text(*xy, s, color=c, fontsize=7.5, ha=ha)
a2.set_title("特征值衰减得越快，收缩越像“砍掉”", fontsize=8)
fig.tight_layout(w_pad=1.4)
sp.save(fig, OUT / "S09-kernel-shrink")
print(f"[2] 男生骨密度 {N} 个不同年龄（缩放到 [0,1]）。平滑样条 df=6：rho_1..9 = {np.round(rho_ss[:9], 3).tolist()}")
for nu, lam, r in info:
    print(f"[2] Gaussian 核 nu={nu}：lambda = {lam:.3g}，rho_1..9 = {np.round(r, 3).tolist()}")


# ---- 3. 5.8.1 节：零空间 H0 决定数据范围外的走向（sbp 对 age） ----
g2 = sah.groupby("age").sbp.agg(["count", "mean"]).reset_index()
ta, na, ya = g2.age.values.astype(float), g2["count"].values.astype(float), g2["mean"].values
lo, hi = ta.min(), ta.max()
sc = lambda a: (a - lo) / (hi - lo)  # noqa: E731
xa = sc(ta)
xx = np.linspace(0, 90, 400)
Wd = np.diag(na)
# (a) 平滑样条：H0 = {1, x} 不受罚
Ka = reinsch_K(xa)
lam_a = bisect_log(lambda L: np.trace(np.linalg.solve(Wd + L * Ka, Wd)), 4)
f_ss = np.linalg.solve(Wd + lam_a * Ka, Wd @ ya)
y_ss = natural_eval(xa, f_ss, sc(xx))
# Gaussian 核（nu = 10，[0,1] 尺度）：(b) 什么都罚；(c) 常数不受罚。加权最小二乘：min sum n_j (y_j - f_j)^2 + lam a^T K a
nu = 10.0
Kg = np.exp(-nu * (xa[:, None] - xa[None, :]) ** 2)
kx = np.exp(-nu * (sc(xx)[:, None] - xa[None, :]) ** 2)


def kr_fit(lam, const):
    # f = b0 + K a；一阶条件：W(y - b0 - K a) = lam a，且 const 时 1^T W (y - b0 - K a) = 0
    A = np.linalg.inv(Wd @ Kg + lam * np.eye(len(xa)))
    if not const:
        a = A @ (Wd @ ya)
        return 0.0, a
    one = np.ones(len(xa))
    b0 = (one @ Wd @ (ya - Kg @ A @ Wd @ ya)) / (one @ Wd @ (one - Kg @ A @ Wd @ one))
    return b0, A @ (Wd @ (ya - b0))


def kr_df(lam, const):
    H = Kg @ np.linalg.inv(Wd @ Kg + lam * np.eye(len(xa))) @ Wd
    if const:
        one = np.ones(len(xa))
        P = np.eye(len(xa)) - H
        c = one @ Wd @ P
        H = H + np.outer(P @ one, c) / (c @ one)
    return np.trace(H)


fig, ax = plt.subplots(figsize=(4.9, 3.0))
ax.axvspan(lo, hi, color=sp.LIGHT, alpha=0.5, lw=0)
ax.plot(sah.age, sah.sbp, ".", color=sp.CONTEXT, ms=2.5, alpha=0.5)
ax.plot(xx, y_ss, color=sp.BLUE, lw=1.6, label="平滑样条（$\\mathcal{H}_0$ = 常数与直线）")
res = {}
for const, col, lab in [(True, sp.GREEN, "Gaussian 核 + 不受罚的常数"), (False, sp.VERMILLION, "Gaussian 核，全部受罚")]:
    lam = bisect_log(lambda L: kr_df(L, const), 4)
    b0, a = kr_fit(lam, const)
    yy = b0 + kx @ a
    ax.plot(xx, yy, color=col, lw=1.4, ls="--" if not const else "-", label=lab)
    res[const] = (lam, kr_df(lam, const), yy)
ax.axhline(np.average(ya, weights=na), color=sp.INK2, lw=0.6, ls=":")
ax.text(88, np.average(ya, weights=na) + 3, "样本均值", ha="right", fontsize=7, color=sp.INK2)
ax.set_xlim(0, 90)
ax.set_ylim(0, 230)
ax.set_xlabel("年龄（岁）；灰色带为数据范围")
ax.set_ylabel("收缩压 sbp（mmHg）")
ax.legend(frameon=False, fontsize=7, loc="lower center")
sp.save(fig, OUT / "S09-nullspace")
at = lambda yv, a0: np.interp(a0, xx, yv)  # noqa: E731
print(f"[3] age 取值 {len(ta)} 个（{lo:.0f}–{hi:.0f} 岁），各方法 df 约 4（平滑样条 {np.trace(np.linalg.solve(Wd + lam_a * Ka, Wd)):.2f}）")
print(f"[3] 30/60/90 岁：平滑样条 {[round(at(y_ss, a), 1) for a in (30, 60, 90)]}，"
      f"核+常数 {[round(at(res[True][2], a), 1) for a in (30, 60, 90)]}（df {res[True][1]:.2f}），"
      f"全部受罚 {[round(at(res[False][2], a), 1) for a in (30, 60, 90)]}（df {res[False][1]:.2f}）；0 岁：{[round(at(v, 0), 1) for v in (y_ss, res[True][2], res[False][2])]}")
