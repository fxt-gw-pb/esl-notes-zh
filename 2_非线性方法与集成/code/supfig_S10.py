"""S10（第 6 章 核平滑方法）补充图。运行：python3 code/supfig_S10.py（任意目录均可，约 10 秒）。
输出 figures/sup/S10-*.pdf/.png。
数据：code/data/S10_saheart.csv 由 code/S10_mixture.R 导出（ElemStatLearn 的 SAheart：sbp、age、chd）。
模拟沿用原书图 6.1 的 Y = sin(4X) + ε；ε 的标准差取 1/3（按图 6.1 散点的离散程度判断，见本章勘误）。
局部回归都是线性平滑器 f_hat(x0) = sum_i l_i(x0) y_i，偏倚与方差按 l(x0) 精确计算，不做蒙特卡罗。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
SIGMA = 1 / 3
LOG = []


def note(s):
    LOG.append(s)
    print(s)


def tricube(t):
    t = np.abs(t)
    return np.where(t < 1, (1 - t ** 3) ** 3, 0.0)


def eqkernel(x, x0, h, d):
    """局部 d 次多项式回归（三立方核，窗口半宽 h）在 x0 处的等价核 l(x0)。以 x0 为中心展开，截距即拟合值。"""
    w = tricube((x - x0) / h)
    B = np.vander(x - x0, d + 1, increasing=True)
    BW = B.T * w
    return np.linalg.solve(BW @ B, BW)[0]


def nn_halfwidth(x, x0, k):
    return np.sort(np.abs(x - x0))[k - 1]


# ---------------------------------------------------------------- 图 1：度量窗口与最近邻窗口
def fig_window():
    N = 200
    u = (np.arange(N) + 0.5) / N
    x = (1.6 - np.sqrt(2.56 - 2.4 * u)) / 1.2          # 密度 p(x) = 1.6 - 1.2x 的分位数设计
    f = lambda t: 3 * (t - 0.5) ** 2                     # 曲率处处相同（f'' = 6），偏倚的变化只来自窗口
    lam = 0.2
    tr_metric = sum(eqkernel(x, xi, lam, 1)[i] for i, xi in enumerate(x))
    ks = np.arange(20, 120)
    trs = np.array([sum(eqkernel(x, xi, nn_halfwidth(x, xi, k) * 1.0001, 1)[i] for i, xi in enumerate(x)) for k in ks])
    k = int(ks[np.argmin(np.abs(trs - tr_metric))])
    note(f"[window] metric lam={lam}: df={tr_metric:.2f}; NN k={k}: df={trs[ks == k][0]:.2f}")
    g = np.linspace(0.02, 0.98, 193)
    res = {}
    for name in ("metric", "nn"):
        H, SD, BI = [], [], []
        for x0 in g:
            h = lam if name == "metric" else nn_halfwidth(x, x0, k) * 1.0001
            l = eqkernel(x, x0, h, 1)
            H.append(h)
            SD.append(SIGMA * np.sqrt(np.sum(l ** 2)))
            BI.append(l @ f(x) - f(x0))
        res[name] = np.array(H), np.array(SD), np.array(BI)
    inner = (g > 0.25) & (g < 0.75)
    for name in res:
        H, SD, BI = res[name]
        note(f"[window] {name}: 0.25<x<0.75 内 sd {SD[inner].min():.3f}-{SD[inner].max():.3f}, "
             f"bias {BI[inner].min():.4f}-{BI[inner].max():.4f}, h {H[inner].min():.3f}-{H[inner].max():.3f}")

    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.3), sharex=True)
    a = axs[0, 0]
    gg = np.linspace(0, 1, 101)
    a.fill_between(gg, 1.6 - 1.2 * gg, color=sp.LIGHT, lw=0)
    a.plot(x, np.full(N, 0.06), "|", color=sp.INK2, ms=6, mew=0.5)
    a.set_ylim(0, 1.8)
    a.set_title("(a) $X$ 的密度：左密右疏", loc="left")
    a.set_ylabel("密度 $p(x)$")
    lab = {"metric": f"度量窗口（$\\lambda = {lam}$）", "nn": f"最近邻窗口（$k = {k}$）"}
    col = {"metric": sp.BLUE, "nn": sp.VERMILLION}
    for name in res:
        H, SD, BI = res[name]
        axs[0, 1].plot(g, H, color=col[name], label=lab[name])
        axs[1, 0].plot(g, SD, color=col[name])
        axs[1, 1].plot(g, BI, color=col[name])
    axs[0, 1].set_title("(b) 窗口半宽 $h(x)$", loc="left")
    axs[0, 1].legend(loc="upper left")
    axs[1, 0].set_title("(c) 标准差 $\\sigma\\|l(x)\\|$", loc="left")
    axs[1, 1].set_title("(d) 偏倚 $\\mathrm{E}\\hat f(x) - f(x)$", loc="left")
    axs[1, 1].axhline(0, color=sp.CONTEXT, lw=0.6)
    for a in axs[1]:
        a.set_xlabel("$x$")
    axs[1, 0].set_ylim(0, 0.15)
    axs[1, 1].set_ylim(-0.01, 0.036)
    for a in axs.flat:
        a.axvspan(0, lam, color=sp.GRID, alpha=0.6, lw=0)
        a.axvspan(1 - lam, 1, color=sp.GRID, alpha=0.6, lw=0)
        a.set_xlim(0, 1)
    fig.tight_layout()
    sp.save(fig, OUT / "S10-window")


# ---------------------------------------------------------------- 图 2：局部多项式次数 d = 0–3
def fig_degree():
    N = 100
    x = (np.arange(N) + 0.5) / N
    f = lambda t: np.sin(4 * t)
    lam = 0.2
    g = np.linspace(0.0, 1.0, 201)
    cols = [sp.ORANGE, sp.BLUE, sp.GREEN, sp.PURPLE]
    names = ["常数（$d = 0$）", "线性（$d = 1$）", "二次（$d = 2$）", "三次（$d = 3$）"]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.5))
    for d in range(4):
        L = np.array([eqkernel(x, x0, lam, d) for x0 in g])
        bias = L @ f(x) - f(g)
        var = SIGMA ** 2 * np.sum(L ** 2, axis=1)
        mse = bias ** 2 + var
        inner = (g >= lam) & (g <= 1 - lam)
        note(f"[degree] d={d}: 平均 MSE 全区间 {mse.mean():.5f}，内部 {mse[inner].mean():.5f}，"
             f"边界 {mse[~inner].mean():.5f}；var(0)={var[0]:.4f} var(0.5)={var[100]:.4f}；"
             f"|bias| 最大 {np.abs(bias).max():.3f}（x={g[np.argmax(np.abs(bias))]:.2f}），内部最大 {np.abs(bias[inner]).max():.4f}")
        axs[0].plot(g, bias, color=cols[d], label=names[d])
        axs[1].plot(g, var, color=cols[d])
        axs[2].plot(g, mse, color=cols[d])
    axs[0].set_ylim(-0.1, 0.1)
    axs[0].axhline(0, color=sp.CONTEXT, lw=0.6)
    axs[0].set_title("偏倚", loc="left")
    axs[1].set_title("方差 $\\sigma^2\\|l(x)\\|^2$", loc="left")
    axs[2].set_title("均方误差 = 偏倚$^2$ + 方差", loc="left")
    axs[1].set_ylim(0, 0.03)
    axs[2].set_ylim(0, 0.03)
    for a in axs:
        a.set_xlabel("$x$")
        a.set_xlim(0, 1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    sp.save(fig, OUT / "S10-degree")


# ---------------------------------------------------------------- 图 3：核密度估计的带宽
def silverman(v):
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    return 0.9 * min(v.std(ddof=1), iqr / 1.34) * len(v) ** (-0.2)


def kde(v, g, lam):
    return norm.pdf((g[:, None] - v[None, :]) / lam).mean(axis=1) / lam


def fig_kde(df):
    v = df.sbp[df.chd == 1].to_numpy(float)
    g = np.linspace(95, 225, 1301)
    hs = silverman(v)
    note(f"[kde] CHD 组 n={len(v)}，Silverman 带宽 {hs:.2f}；sbp 为偶数的比例 {(df.sbp % 2 == 0).mean():.3f}")
    width = 15.0
    box = np.array([(np.abs(v - x0) <= width / 2).sum() for x0 in g]) / (len(v) * width)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    a = axs[0]
    a.plot(g, box, color=sp.CONTEXT, lw=1.0, label=f"式 (6.21)：宽 {width:.0f} 的窗口内计数")
    a.plot(g, kde(v, g, width / np.sqrt(12)), color=sp.BLUE,
           label=f"式 (6.22)：Gaussian 核，$\\lambda = {width / np.sqrt(12):.1f}$")
    a.set_title("(a) 计数估计与 Parzen 估计", loc="left")
    a.legend(loc="upper right", fontsize=7)
    a = axs[1]
    a.hist(v, bins=np.arange(100, 222, 4), density=True, color=sp.GRID, lw=0)
    for lam, c in ((2.0, sp.ORANGE), (hs, sp.BLUE), (20.0, sp.GREEN)):
        lab = f"$\\lambda = {lam:.1f}$" + ("（Silverman 法则）" if lam == hs else "")
        a.plot(g, kde(v, g, lam), color=c, label=lab)
    a.set_title("(b) Gaussian 核取不同带宽", loc="left")
    a.legend(loc="upper right", fontsize=7)
    for a in axs:
        a.plot(v, np.full(len(v), -0.0008), "|", color=sp.INK2, ms=5, mew=0.5)
        a.set_xlabel("收缩压（mmHg，CHD 组）")
        a.set_xlim(95, 225)
    axs[0].set_ylabel("密度估计")
    fig.tight_layout()
    sp.save(fig, OUT / "S10-kde")


# ---------------------------------------------------------------- 图 4：两种后验概率估计的尾部
def local_logit(x, y, g, span):
    N = len(x)
    k = int(np.ceil(span * N))
    out = []
    for x0 in g:
        h = nn_halfwidth(x, x0, k) * 1.0001
        w = tricube((x - x0) / h)
        B = np.column_stack([np.ones(N), x - x0])
        beta = np.array([np.log(y.mean() / (1 - y.mean())), 0.0])
        for _ in range(100):
            p = expit(B @ beta)
            step = np.linalg.solve((B.T * (w * p * (1 - p))) @ B, B.T @ (w * (y - p)))
            beta = beta + step
            if np.abs(step).max() < 1e-10:
                break
        out.append(expit(beta[0]))
    return np.array(out)


def fig_posterior(df):
    x = df.sbp.to_numpy(float)
    y = df.chd.to_numpy(float)
    g = np.linspace(100, 220, 601)
    x1, x0 = x[y == 1], x[y == 0]
    h1, h0 = silverman(x1), silverman(x0)
    p1 = len(x1) / len(x)
    d1, d0 = p1 * kde(x1, g, h1), (1 - p1) * kde(x0, g, h0)
    post_kde = d1 / (d1 + d0)
    span = 0.5
    post_loc = local_logit(x, y, g, span)
    # 线性 logistic（Newton）
    B = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(50):
        p = expit(B @ beta)
        beta = beta + np.linalg.solve((B.T * (p * (1 - p))) @ B, B.T @ (y - p))
    post_lin = expit(beta[0] + beta[1] * g)
    for s in (150, 170, 180, 186, 192, 198, 204, 210, 216):
        i = np.argmin(np.abs(g - s))
        note(f"[posterior] sbp={s}: KDE {post_kde[i]:.2f}, 局部 logistic {post_loc[i]:.2f}, 线性 {post_lin[i]:.2f}；"
             f"log10 密度 CHD {np.log10(d1[i]):.2f} 无 CHD {np.log10(d0[i]):.2f}")
    note(f"[posterior] 带宽 CHD {h1:.2f}，无 CHD {h0:.2f}；sbp>180 的人数 CHD {np.sum(x1 > 180)}，无 CHD {np.sum(x0 > 180)}；"
         f"sbp>180 的值 CHD {sorted(x1[x1 > 180].astype(int))}，无 CHD {sorted(x0[x0 > 180].astype(int))}")
    # 分组观测比例：按 sbp 的十分位数分组
    q = np.quantile(x, np.linspace(0, 1, 11))
    grp = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 9)
    gx = np.array([x[grp == j].mean() for j in range(10)])
    gy = np.array([y[grp == j].mean() for j in range(10)])

    fig, axs = plt.subplots(2, 1, figsize=(5.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    a = axs[0]
    a.plot(g, np.log10(d1), color=sp.VERMILLION, label="CHD：$\\log_{10}\\hat\\pi_1\\hat f_1(x)$")
    a.plot(g, np.log10(d0), color=sp.BLUE, label="无 CHD：$\\log_{10}\\hat\\pi_0\\hat f_0(x)$")
    a.set_ylabel("$\\log_{10}$（先验 × 密度）")
    a.set_ylim(-4.5, -1.5)
    a.legend(loc="lower left", fontsize=7)
    a.set_title("(a) 两类的先验 × 密度，对数尺度", loc="left")
    a = axs[1]
    a.plot(g, post_kde, color=sp.BLUE, label="核密度估计 + 贝叶斯公式，式 (6.25)")
    a.plot(g, post_loc, color=sp.VERMILLION, label=f"局部线性 logistic（最近邻跨度 {span:.0%}）")
    a.plot(g, post_lin, color=sp.CONTEXT, ls="--", lw=1.0, label="线性 logistic")
    a.scatter(gx, gy, s=12, color=sp.INK, zorder=3, label="按 sbp 十分位分组的观测比例")
    a.plot(x1, np.full(len(x1), 0.985), "|", color=sp.VERMILLION, ms=5, mew=0.5)
    a.plot(x0, np.full(len(x0), 0.015), "|", color=sp.BLUE, ms=5, mew=0.5)
    a.axhline(0.5, color=sp.CONTEXT, lw=0.6)
    a.set_ylim(0, 1)
    a.set_ylabel("$\\widehat{\\Pr}(\\mathrm{CHD} \\mid \\mathrm{sbp})$")
    a.set_xlabel("收缩压（mmHg）")
    a.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0, 0.95))
    a.set_title("(b) 后验概率的三种估计", loc="left")
    for a in axs:
        a.axvspan(180, 220, color=sp.GRID, alpha=0.6, lw=0)
        a.set_xlim(100, 220)
    fig.tight_layout()
    sp.save(fig, OUT / "S10-posterior")


# ---------------------------------------------------------------- 图 5：朴素贝叶斯
def fig_naive_bayes():
    rho = 0.8
    S = np.array([[1, rho], [rho, 1]])
    Si = np.linalg.inv(S)
    t = np.linspace(-3.6, 3.6, 301)
    X1, X2 = np.meshgrid(t, t)
    P = np.stack([X1, X2], -1)

    def mahal(mu, M):
        D = P - mu
        return np.einsum("...i,ij,...j->...", D, M, D)

    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5))
    cases = [("(a) 均值差沿 $(1, 1)$ 方向", np.array([0.8, 0.8])), ("(c) 均值差只在 $X_1$ 上", np.array([1.0, 0.0]))]
    for a, (title, m) in zip((axs[0], axs[2]), cases):
        for sgn, c in ((-1, sp.BLUE), (1, sp.VERMILLION)):
            mu = sgn * m
            a.contour(X1, X2, mahal(mu, Si), levels=[1, 4], colors=[c], linewidths=1.0)
            a.contour(X1, X2, mahal(mu, np.eye(2)), levels=[1, 4], colors=[c], linewidths=0.8, linestyles="--")
        delta = 2 * m
        wt = Si @ delta                       # 真实贝叶斯边界 wt'x = 0
        wn = delta                            # 朴素贝叶斯边界（边际方差都是 1）：delta'x = 0
        for w, ls, lab in ((wt, "-", "贝叶斯边界"), (wn, "--", "朴素贝叶斯边界")):
            if abs(w[1]) > 1e-9:
                a.plot(t, -w[0] * t / w[1], color=sp.INK, ls=ls, lw=1.2, label=lab)
            else:
                a.axvline(0, color=sp.INK, ls=ls, lw=1.2, label=lab)
        Delta = np.sqrt(delta @ Si @ delta)
        err_b = norm.cdf(-Delta / 2)
        # 朴素贝叶斯规则 delta'x > 0 的误分类率：delta'X ~ N(±delta'm, delta'S delta)
        err_n = norm.cdf(-(delta @ m) / np.sqrt(delta @ S @ delta))
        note(f"[nb] {title}: 贝叶斯误分类率 {err_b:.3f}，朴素贝叶斯 {err_n:.3f}")
        a.text(0.0, 1.02, f"误分类率：贝叶斯 {err_b:.0%}，朴素贝叶斯 {err_n:.0%}", transform=a.transAxes,
               va="bottom", fontsize=7, color=sp.INK2)
        a.set_xlim(-3.6, 3.6)
        a.set_ylim(-3.6, 3.6)
        a.set_aspect("equal")
        a.set_xlabel("$X_1$")
        a.set_ylabel("$X_2$")
        a.set_title(title, loc="left", pad=13)
    # (b) 情形 (a) 沿边界法向的后验概率
    m = np.array([0.8, 0.8])
    delta = 2 * m
    s = np.linspace(-3, 3, 301)
    u = np.array([1, 1]) / np.sqrt(2)
    lt = (Si @ delta) @ u * s
    ln = delta @ u * s
    a = axs[1]
    a.plot(s, expit(lt), color=sp.INK, label="真实后验")
    a.plot(s, expit(ln), color=sp.INK, ls="--", label="朴素贝叶斯")
    for p in (0.25, 0.75):
        s0 = np.log(p / (1 - p)) / ((Si @ delta) @ u)
        a.plot([s0, s0], [0, p], color=sp.CONTEXT, lw=0.6)
        a.plot(s0, expit(delta @ u * s0), "o", color=sp.INK, ms=3)
        note(f"[nb] 真实后验 {p} 处，朴素贝叶斯给出 {expit(delta @ u * s0):.3f}")
    a.set_xlabel("沿 $(1, 1)$ 方向的坐标")
    a.set_ylabel("$\\Pr(G = 2 \\mid x)$")
    a.set_title("(b) 情形 (a) 的后验概率", loc="left", pad=13)
    a.legend(loc="upper left", fontsize=7)
    a.text(0.03, 0.74, "三幅图里：实线 = 真实分布，\n虚线 = 朴素贝叶斯", transform=a.transAxes,
           ha="left", va="top", fontsize=6.5, color=sp.INK2)
    a.set_xlim(-3, 3)
    a.set_ylim(0, 1)
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "S10-naive-bayes")


# ---------------------------------------------------------------- 图 6：混合模型的归属概率
def em2(x, mu, s2, a, tol=1e-10, maxit=5000):
    ll_old = -np.inf
    for _ in range(maxit):
        d1 = a * norm.pdf(x, mu[0], np.sqrt(s2[0]))
        d2 = (1 - a) * norm.pdf(x, mu[1], np.sqrt(s2[1]))
        r2 = d2 / (d1 + d2)
        ll = np.log(d1 + d2).sum()
        if ll - ll_old < tol:
            break
        ll_old = ll
        a = 1 - r2.mean()
        mu = np.array([np.sum((1 - r2) * x) / np.sum(1 - r2), np.sum(r2 * x) / np.sum(r2)])
        s2 = np.array([np.sum((1 - r2) * (x - mu[0]) ** 2) / np.sum(1 - r2), np.sum(r2 * (x - mu[1]) ** 2) / np.sum(r2)])
    return mu, s2, np.array([a, 1 - a]), ll


def fig_mixture(df):
    x = df.age.to_numpy(float)
    y = df.chd.to_numpy(float)
    mu, s2, al, ll = em2(x, np.array([35.0, 58.0]), np.array([100.0, 20.0]), 0.6)
    note(f"[mixture] mu={mu.round(1)}, Sigma={s2.round(1)}, alpha={al.round(2)}, loglik={ll:.2f}")
    g = np.linspace(10, 80, 1401)
    c1 = al[0] * norm.pdf(g, mu[0], np.sqrt(s2[0]))
    c2 = al[1] * norm.pdf(g, mu[1], np.sqrt(s2[1]))
    r2 = c2 / (c1 + c2)
    cross = g[1:][np.diff(np.sign(r2 - 0.5)) != 0]
    note(f"[mixture] r2 = 0.5 于 age = {cross.round(1)}；r2 最大 {r2.max():.3f} 于 age = {g[np.argmax(r2)]:.1f}；"
         f"r2(64) = {r2[np.argmin(np.abs(g - 64))]:.3f}；未加权成分 2 峰高 {norm.pdf(0) / np.sqrt(s2[1]):.3f}，"
         f"混合密度最大 {(c1 + c2).max():.3f}")
    B = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(50):
        p = expit(B @ beta)
        beta = beta + np.linalg.solve((B.T * (p * (1 - p))) @ B, B.T @ (y - p))
    pl = expit(beta[0] + beta[1] * g)
    note(f"[mixture] logistic: p = 0.5 于 age = {-beta[0] / beta[1]:.1f}")
    edges = np.arange(15, 70, 5)
    gx, gy, gn = [], [], []
    for lo in edges[:-1]:
        sel = (x >= lo) & (x < lo + 5)
        if sel.sum():
            gx.append(x[sel].mean())
            gy.append(y[sel].mean())
            gn.append(sel.sum())

    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    a = axs[0]
    a.hist(x, bins=np.arange(14.5, 65, 5), density=True, color=sp.GRID, lw=0)
    a.plot(g, c1, color=sp.ORANGE, label="$\\hat\\alpha_1\\phi(x; \\hat\\mu_1, \\hat\\Sigma_1)$")
    a.plot(g, c2, color=sp.SKY, label="$\\hat\\alpha_2\\phi(x; \\hat\\mu_2, \\hat\\Sigma_2)$")
    a.plot(g, c1 + c2, color=sp.GREEN, lw=1.8, label="两者之和 $\\hat f(x)$")
    a.set_title("(a) 乘上混合比例后再相加", loc="left")
    a.set_ylabel("密度")
    a.legend(loc="upper left", fontsize=7)
    a = axs[1]
    a.plot(g, r2, color=sp.GREEN, lw=1.6, label="$\\hat r_{2}(x)$：属于成分 2 的概率（不用 CHD）")
    a.plot(g, pl, color=sp.CONTEXT, ls="--", lw=1.0, label="线性 logistic 的 $\\widehat{\\Pr}(\\mathrm{CHD} \\mid x)$")
    a.scatter(gx, gy, s=np.array(gn) / 3, color=sp.INK, zorder=3, label="每 5 岁一组的 CHD 比例")
    a.axhline(0.5, color=sp.CONTEXT, lw=0.6)
    for c in cross:
        a.annotate(f"{c:.1f}", (c, 0.5), xytext=(c + (-7 if c < 60 else 2), 0.42), fontsize=7, color=sp.GREEN)
    a.set_ylim(0, 1)
    a.set_title("(b) 归属概率与 CHD 比例", loc="left")
    a.legend(loc="upper left", fontsize=6.5)
    for a in axs:
        a.axvspan(64.5, 80, color=sp.GRID, alpha=0.6, lw=0)
        a.set_xlim(10, 80)
        a.set_xlabel("年龄（岁）")
    fig.tight_layout()
    sp.save(fig, OUT / "S10-mixture")


if __name__ == "__main__":
    df = pd.read_csv(DATA / "S10_saheart.csv")
    fig_window()
    fig_degree()
    fig_kde(df)
    fig_posterior(df)
    fig_naive_bayes()
    fig_mixture(df)
