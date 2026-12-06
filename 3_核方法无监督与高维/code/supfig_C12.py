"""C12（CASI 第 15 章配套译读）补充图。运行：python3 code/supfig_C12.py（任意目录均可）。
输出 figures/sup/C12-empnull.pdf/.png，数字打印到屏幕并另存 code/supfig_C12.out。
  C12-empnull  CASI 15.5 节后：z 值相关时，单次研究中原假设 z 值的实际分布比 N(0,1) 宽或窄；
               理论原假设与经验原假设（注记 †8 极大似然的分箱版本）下 BH 的错误发现比例。
全部为模拟数据，脚本里现算。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
OK = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def make_z(rng, N=5000, N1=250, mu=3.0, rho=0.8, K=50):
    """K 个公共因子 W，载荷为随机正负号乘 sqrt(rho/K)，每个 z 的边际方差为 1；前 N1 个为非原假设，均值 mu。
    给定 W 时，原假设 z 值在各基因间近似服从 N(0, 1 - rho + rho |W|^2 / K)：这一次研究的原假设分布可宽可窄。"""
    A = rng.choice([-1.0, 1.0], size=(N, K)) * np.sqrt(rho / K)
    W = rng.standard_normal(K)
    z = A @ W + np.sqrt(1 - rho) * rng.standard_normal(N)
    z[:N1] += mu
    return z, np.arange(N) < N1, W


def null_mle(z, half=1.5, width=0.1):
    """经验原假设分布：在 |z - 中位数| < half 的中心区间上，对直方图计数做 Poisson 回归，期望计数的对数取二次式。
    这等价于 CASI 注记 †8 截断正态极大似然（locfdr 的默认做法）的分箱近似；区间半宽固定为 half，不按 IQR 自适应。"""
    m = np.median(z)
    edges = np.arange(m - half, m + half + 1e-9, width)
    cnt, _ = np.histogram(z, edges)
    x = (edges[:-1] + edges[1:]) / 2
    Xd = np.column_stack([np.ones_like(x), x - m, (x - m) ** 2])
    b = np.array([np.log(cnt.mean() + 1), 0.0, -0.5])
    for _ in range(50):  # Poisson 回归的迭代加权最小二乘
        eta = Xd @ b
        mu_ = np.exp(eta)
        wls = Xd.T @ (Xd * mu_[:, None])
        b_new = b + np.linalg.solve(wls, Xd.T @ (cnt - mu_))
        if np.max(np.abs(b_new - b)) < 1e-10:
            b = b_new
            break
        b = b_new
    s2 = -1 / (2 * b[2])
    d0 = m + b[1] * s2
    return d0, np.sqrt(s2)


def bh(p, q):
    n = len(p)
    o = np.argsort(p)
    ok = np.flatnonzero(p[o] <= q * np.arange(1, n + 1) / n)
    r = np.zeros(n, bool)
    if len(ok):
        r[o[:ok[-1] + 1]] = True
    return r


def empnull():
    say("== C12-empnull")
    rng = np.random.default_rng(1505)
    R, q = 500, 0.1
    rows = []
    keep = {}
    for r in range(R):
        z, alt, W = make_z(rng)
        s_true = np.std(z[~alt])  # 这一次原假设 z 值的实际离散程度
        d0, s0 = null_mle(z)
        out = [s_true, d0, s0]
        for d, s in ((0.0, 1.0), (d0, s0)):
            rej = bh(2 * norm.sf(np.abs(z - d) / s), q)
            out += [rej.sum(), (rej & ~alt).sum() / max(rej.sum(), 1), (rej & alt).sum()]
        rows.append(out)
        keep[r] = (z, alt, d0, s0, s_true)
    A = np.array(rows)
    say(f"  N = 5000 个 z 值，其中 250 个非原假设（均值 3）；50 个公共因子，载荷为随机正负号，rho = 0.8（两两相关系数均值 0、标准差 0.11）；{R} 次模拟，BH 取 q = {q}（双侧）")
    say(f"  原假设 z 值的实际标准差：中位数 {np.median(A[:, 0]):.3f}，5%–95% 分位数 {np.quantile(A[:, 0], 0.05):.3f}–{np.quantile(A[:, 0], 0.95):.3f}")
    rel = A[:, 2] / A[:, 0] - 1
    say(f"  sigma0 估计相对实际标准差偏大：平均 {rel.mean():.3f}，中位数 {np.median(rel):.3f}；按实际标准差 <0.9、0.9–1.1、>1.1 分层的平均 "
        + "、".join(f"{rel[(A[:, 0] >= lo) & (A[:, 0] < hi)].mean():.3f}" for lo, hi in ((0, 0.9), (0.9, 1.1), (1.1, 9))))
    say(f"  估计的 sigma0 与实际标准差的相关系数 {np.corrcoef(A[:, 0], A[:, 2])[0, 1]:.3f}；delta0 估计的中位数 {np.median(A[:, 1]):.3f}，5%–95% {np.quantile(A[:, 1], 0.05):.3f}–{np.quantile(A[:, 1], 0.95):.3f}")
    for lab, j in (("理论原假设 N(0,1)", 3), ("经验原假设", 6)):
        fd = A[:, j + 1]
        say(f"  {lab}：拒绝数中位数 {np.median(A[:, j]):.0f}（5%–95% {np.quantile(A[:, j], 0.05):.0f}–{np.quantile(A[:, j], 0.95):.0f}），"
            f"平均 Fdp {fd.mean():.3f}，Fdp 的标准差 {fd.std():.3f}，Fdp > 0.3 的比例 {np.mean(fd > 0.3):.3f}，检出真效应中位数 {np.median(A[:, j + 2]):.0f}/250")
    for lo, hi in ((0, 0.9), (0.9, 1.1), (1.1, 9)):
        sel = (A[:, 0] >= lo) & (A[:, 0] < hi)
        say(f"  实际标准差在 [{lo}, {hi if hi < 9 else '∞'}) 的 {sel.sum()} 次：理论原假设平均 Fdp {A[sel, 4].mean():.3f}、拒绝数中位数 {np.median(A[sel, 3]):.0f}；"
            f"经验原假设平均 Fdp {A[sel, 7].mean():.3f}、拒绝数中位数 {np.median(A[sel, 6]):.0f}")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    pick = [min(range(R), key=lambda k: abs(A[k, 0] - v)) for v in (np.quantile(A[:, 0], 0.05), np.quantile(A[:, 0], 0.95))]
    bins = np.linspace(-5, 7, 61)
    for ax, k, ttl in zip(axs[:2], pick, ("(a) 一次原假设偏窄的研究", "(b) 一次原假设偏宽的研究")):
        z, alt, d0, s0, st = keep[k]
        ax.hist(z, bins=bins, color=OK[1], alpha=0.7)
        xx = np.linspace(-5, 7, 400)
        scale = len(z) * 0.95 * (bins[1] - bins[0])
        ax.plot(xx, scale * norm.pdf(xx), color="0.3", lw=0.9, ls="--", label="理论原假设 N(0,1)")
        ax.plot(xx, scale * norm.pdf(xx, d0, s0), color=OK[5], lw=1.1, label=f"经验原假设（σ₀ = {s0:.2f}）".replace("σ₀", r"$\hat{\sigma}_0$"))
        ax.set_xlabel("$z$ 值")
        ax.set_title(ttl, fontsize=8.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)          # 上方留出图例的位置
        ax.legend(frameon=False, fontsize=6.0, loc="upper right", handlelength=1.4)
    axs[0].set_ylabel("个数（共 5000）")
    ax = axs[2]
    ax.scatter(A[:, 0], A[:, 4], s=5, color=OK[0], alpha=0.6, label="理论原假设")
    ax.scatter(A[:, 0], A[:, 7], s=5, color=OK[4], alpha=0.6, label="经验原假设")
    ax.axhline(q, color="0.4", lw=0.7, ls="--")
    ax.set_xlabel("这一次原假设 $z$ 值的实际标准差")
    ax.set_ylabel("BH 的错误发现比例 Fdp")
    ax.set_title("(c) 500 次研究", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.3, loc="upper left", markerscale=2)
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "C12-empnull")


if __name__ == "__main__":
    empnull()
    (HERE / "code" / "supfig_C12.out").write_text("\n".join(LOG) + "\n")
