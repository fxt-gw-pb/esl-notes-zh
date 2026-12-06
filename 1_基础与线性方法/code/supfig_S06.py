"""S06（第 7 章 7.1–7.9 节）补充图。运行：python3 code/supfig_S06.py（任意目录均可，约 1 分钟）。
输出 figures/sup/S06-*.pdf/.png。全部是模拟或解析计算，不用外部数据。
（最优子集的有效参数个数大于 k 那张图已在第 3 章，见 figures/sup/S03-dfmc，这里不重画。）"""
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.special import betaln

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
rng = np.random.default_rng(2026)
warnings.filterwarnings("ignore")


# ---- 1. 式 (7.14)：岭回归的四层误差（不可约误差、模型偏倚、估计偏倚、方差） ----
# 真函数 f(X) = X^T beta + c (X1^2 - 1)，X ~ N(0, Sigma)（等相关 rho）。X1^2 - 1 与所有线性函数正交，
# 所以总体最优线性拟合 beta* = beta，模型偏倚平方 = c^2 Var(X1^2) = 2 c^2，与 lambda 无关；
# 又因 X -> -X 时 (X^T X)^{-1} X^T (X1^2 - 1) 变号，最小二乘的 E[beta_hat] = beta*，估计偏倚恰为 0。
p, N, sig, rho, c = 8, 40, 0.5, 0.6, 0.2
Sigma = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
L = np.linalg.cholesky(Sigma)
beta = np.array([0.6, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0])
R = 4000
Xs = rng.standard_normal((R, N, p)) @ L.T
ys = Xs @ beta + c * (Xs[:, :, 0] ** 2 - 1) + sig * rng.standard_normal((R, N))
lams = np.r_[0, np.geomspace(0.05, 400, 40)]
XtX = np.einsum("rni,rnj->rij", Xs, Xs)
Xty = np.einsum("rni,rn->ri", Xs, ys)
ev = np.linalg.eigvalsh(XtX)                                                        # 每个训练集的 d_j^2
rows = []
for lam in lams:
    B = np.linalg.solve(XtX + lam * np.eye(p), Xty[..., None])[..., 0]          # R x p
    mb = B.mean(0)
    est_b2 = (beta - mb) @ Sigma @ (beta - mb)
    var = np.trace(Sigma @ np.cov(B.T))
    df = (ev / (ev + lam)).sum(1).mean()
    rows.append((df, est_b2, var))
df_, eb2, var_ = map(np.array, zip(*rows))
mod_b2 = 2 * c ** 2
o = np.argsort(df_)
df_, eb2, var_ = df_[o], eb2[o], var_[o]
tot = sig ** 2 + mod_b2 + eb2 + var_
fig, ax = plt.subplots(figsize=(4.8, 3.1))
ax.stackplot(df_, np.full_like(df_, sig ** 2), np.full_like(df_, mod_b2), eb2, var_,
             colors=[sp.LIGHT, sp.GREEN, sp.ORANGE, sp.SKY], alpha=0.9, lw=0)
ax.plot(df_, tot, color=sp.INK, lw=1.2)
i = np.argmin(tot)
ax.plot(df_[i], tot[i], "o", color=sp.INK, ms=4)
ax.annotate(f"总误差最低\n(df ≈ {df_[i]:.1f})", xy=(df_[i], tot[i]), xytext=(df_[i] - 1.6, tot[i] + 0.16),
            fontsize=7.5, color=sp.INK2, arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7))
y0 = 0
for h, lab in [(sig ** 2, "不可约误差 $\\sigma_\\varepsilon^2$"), (mod_b2, "模型偏倚平方（调 $\\lambda$ 不变）")]:
    ax.text(7.85, y0 + h / 2, lab, ha="right", va="center", fontsize=7.5, color=sp.INK)
    y0 += h
ax.text(1.9, sig ** 2 + mod_b2 + eb2[np.searchsorted(df_, 1.9)] / 2, "估计偏倚平方", fontsize=7.5, color=sp.INK, va="center")
k = np.searchsorted(df_, 7.0)
ax.text(7.0, sig ** 2 + mod_b2 + eb2[k] + var_[k] / 2, "方差", fontsize=7.5, color=sp.INK, va="center", ha="right")
ax.set_xlim(1.2, 8)
ax.set_ylim(0, tot[df_ >= 1.2].max() * 1.05)
ax.set_xlabel("岭回归的有效自由度 df($\\lambda$)（越往右收缩越少，最右是最小二乘）")
ax.set_ylabel("期望预测误差")
sp.save(fig, OUT / "S06-four-layers")
print(f"[1] 模型偏倚平方 {mod_b2:.3f}；OLS 估计偏倚平方 {eb2[-1]:.4f}、方差 {var_[-1]:.3f}；"
      f"最低点 df {df_[i]:.2f}、总误差 {tot[i]:.3f}（OLS {tot[-1]:.3f}）")


# ---- 2. 式 (7.21)：Cov(yhat_i, y_i) 长什么样——旧响应与新响应的点云 ----
n = 20
x = np.linspace(0, 1, n)
f = np.sin(2 * np.pi * x)
i0 = 9
R2 = 20000                                                                          # 点云只画前 150 次，误差用全部
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
info = []
for ax, deg in zip(axes, [1, 5, 15]):
    Bm = np.polynomial.legendre.legvander(2 * x - 1, deg)
    S = Bm @ np.linalg.pinv(Bm)
    y = f + rng.standard_normal((R2, n))
    y0 = f + rng.standard_normal((R2, n))
    yh = y @ S.T
    a = slice(0, 150)
    ax.scatter(y0[a, i0], yh[a, i0], s=5, color=sp.CONTEXT, alpha=0.5, lw=0, label="新响应 $Y_i^0$")
    ax.scatter(y[a, i0], yh[a, i0], s=5, color=sp.BLUE, alpha=0.6, lw=0, label="训练响应 $y_i$")
    g = np.linspace(-3, 3.5, 10)
    m = yh[:, i0].mean()
    ax.plot(g, m + S[i0, i0] * (g - f[i0]), color=sp.BLUE, lw=1.3)
    ax.plot(g, np.full_like(g, m), color=sp.INK2, lw=1.1, ls="-")
    ax.plot(g, g, color=sp.INK2, lw=0.8, ls="--")
    tr = ((y[:, i0] - yh[:, i0]) ** 2).mean()
    te = ((y0[:, i0] - yh[:, i0]) ** 2).mean()
    info.append((deg, S[i0, i0], tr, te))
    ax.set_title(f"多项式 {deg} 次（df = {deg + 1}），$S_{{ii}}$ = {S[i0, i0]:.2f}", fontsize=8)
    ax.text(0.04, 0.96, f"训练点误差 {tr:.2f}\n新响应误差 {te:.2f}\n相差 {te - tr:.2f} ≈ 2$S_{{ii}}\\sigma^2$",
            transform=ax.transAxes, va="top", fontsize=7, color=sp.INK)
    ax.set_xlim(-2.5, 3.5)
    ax.set_ylim(-1.8, 3.5)
    ax.set_xlabel("响应值")
axes[0].set_ylabel(r"拟合值 $\hat y_i$")
axes[2].legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.2, markerscale=2)
fig.tight_layout(w_pad=0.6)
sp.save(fig, OUT / "S06-self-influence")
print("[2] " + "；".join(f"{d} 次: S_ii {s:.3f}, 训练 {a:.3f}, 新响应 {b:.3f}, 差 {b - a:.3f}" for d, s, a, b in info))


# ---- 3. 7.7 节末：AIC 与 BIC 随样本量的表现 ----
# 正交设计、sigma = 1 已知、8 个嵌套候选模型（取前 d 个变量，d = 0..8）。
# 第 j 个系数的标准化估计 z_j ~ N(beta_j sqrt(N), 1)；嵌套模型 d 的 -2 loglik = 常数 - sum_{j<=d} z_j^2。
Ns = np.array([20, 40, 80, 160, 400, 1000, 3000, 10000])
D, R3 = 8, 20000


def select(z, pen):
    crit = -np.cumsum(np.c_[np.zeros(len(z)), z ** 2], axis=1) + pen * np.arange(D + 1)
    return crit.argmin(1)


sparse = np.r_[1.0, 0.6, 0.3, np.zeros(5)] * 0.5
decay = 0.6 / np.arange(1, D + 1) ** 1.5
tail = np.r_[np.cumsum((decay ** 2)[::-1])[::-1], 0]                               # sum_{j>d} beta_j^2
res = {k: [] for k in ["aic_ok", "bic_ok", "aic_over", "bic_over", "aic_under", "bic_under", "aic_risk", "bic_risk", "best_risk"]}
for Nn in Ns:
    z = sparse * np.sqrt(Nn) + rng.standard_normal((R3, D))
    a, b = select(z, 2.0), select(z, np.log(Nn))
    for nm, s in [("aic", a), ("bic", b)]:
        res[nm + "_ok"].append((s == 3).mean()); res[nm + "_over"].append((s > 3).mean()); res[nm + "_under"].append((s < 3).mean())
    z2 = decay * np.sqrt(Nn) + rng.standard_normal((R3, D))
    sq = np.c_[np.zeros(R3), np.cumsum((z2 / np.sqrt(Nn) - decay) ** 2, axis=1)]   # 估计误差，按 d 累加
    loss = sq + tail                                                                # R3 x (D+1)：每次模拟、每个 d 的预测误差
    res["aic_risk"].append(loss[np.arange(R3), select(z2, 2.0)].mean())
    res["bic_risk"].append(loss[np.arange(R3), select(z2, np.log(Nn))].mean())
    res["best_risk"].append(loss.mean(0).min())
res = {k: np.array(v) for k, v in res.items()}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
a1.plot(Ns, res["bic_ok"], "o-", color=sp.BLUE, ms=3.5, lw=1.4, label="BIC：选对")
a1.plot(Ns, res["aic_ok"], "o-", color=sp.VERMILLION, ms=3.5, lw=1.4, label="AIC：选对")
a1.plot(Ns, res["bic_over"], "s--", color=sp.BLUE, ms=3, lw=1, label="BIC：选多")
a1.plot(Ns, res["aic_over"], "s--", color=sp.VERMILLION, ms=3, lw=1, label="AIC：选多")
a1.set_xscale("log"); a1.set_ylim(0, 1.02)
a1.set_xlabel("样本量 N"); a1.set_ylabel("比例（20000 次模拟）")
a1.set_title("真模型含 3 个变量（另有 5 个系数为 0）", fontsize=8)
a1.legend(frameon=False, fontsize=7, loc="center right")
a2.plot(Ns, res["aic_risk"] / res["best_risk"], "o-", color=sp.VERMILLION, ms=3.5, lw=1.4, label="AIC")
a2.plot(Ns, res["bic_risk"] / res["best_risk"], "o-", color=sp.BLUE, ms=3.5, lw=1.4, label="BIC")
a2.axhline(1, color=sp.CONTEXT, lw=0.8, ls="--")
a2.set_xscale("log")
a2.set_xlabel("样本量 N"); a2.set_ylabel("预测误差 ÷ 最好的固定模型")
a2.set_title("系数逐个变小、没有恰好为 0 的", fontsize=8)
a2.legend(frameon=False, fontsize=7.5)
fig.tight_layout(w_pad=1.5)
sp.save(fig, OUT / "S06-aic-bic")
print("[3] N:", Ns.tolist())
for k, v in res.items():
    if k != "best_risk":
        print(f"    {k}: " + " ".join(f"{x:.3f}" for x in (v / res['best_risk'] if 'risk' in k else v)))


# ---- 4. 式 (7.39)–(7.40)：Laplace 近似与 -(d/2) log N（二项模型，均匀先验） ----
phat = 0.6
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
th = np.linspace(0.3, 0.9, 600)
for Nn, col in [(10, sp.SKY), (100, sp.BLUE), (1000, sp.GREEN)]:
    kk = phat * Nn
    ll = kk * np.log(th) + (Nn - kk) * np.log(1 - th)
    llmax = kk * np.log(phat) + (Nn - kk) * np.log(1 - phat)
    a1.plot(th, np.exp(ll - llmax), color=col, lw=1.4, label=f"N = {Nn}")
    s = np.sqrt(phat * (1 - phat) / Nn)
    a1.plot(th, np.exp(-(th - phat) ** 2 / (2 * s ** 2)), color=col, lw=0.9, ls="--")
a1.set_xlabel(r"参数 $\theta$（事件概率）")
a1.set_ylabel("似然 ÷ 似然的极大值")
a1.set_title("实线：精确似然；虚线：Laplace 的正态近似", fontsize=8)
a1.text(0.30, 0.97, "峰宽 ∝ $N^{-1/2}$\n积分 ≈ 峰高 × 峰宽", fontsize=7.5, color=sp.INK2, va="top")
a1.legend(frameon=False, fontsize=7, loc="upper right")
Ng = np.unique(np.round(np.geomspace(10, 10000, 25) / 5) * 5).astype(int)
ks = np.round(phat * Ng)
exact = betaln(ks + 1, Ng - ks + 1) - (ks * np.log(ks / Ng) + (Ng - ks) * np.log(1 - ks / Ng))
lap = -0.5 * np.log(Ng) + 0.5 * np.log(2 * np.pi * phat * (1 - phat))
a2.plot(Ng, exact, "o", color=sp.BLUE, ms=3.5, label="精确：对数边际似然减去极大对数似然")
a2.plot(Ng, lap, color=sp.VERMILLION, lw=1.2, label=r"Laplace：$-\frac{1}{2}\log N + $ 常数")
a2.set_xscale("log")
a2.set_xlabel("样本量 N")
a2.set_ylabel("对数尺度上的差")
a2.set_title("每多一个参数，扣掉约 $\\frac{1}{2}\\log N$", fontsize=8)
a2.legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(w_pad=1.5)
sp.save(fig, OUT / "S06-laplace")
print(f"[4] N=10: 精确 {exact[0]:.3f}, Laplace {lap[0]:.3f}; N={Ng[-1]}: 精确 {exact[-1]:.3f}, Laplace {lap[-1]:.3f}")
