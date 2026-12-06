"""S21（第 18 章 18.6–18.7 节）补充图。运行：python3 code/supfig_S21.py [图名 ...]（任意目录均可）。
输出 figures/sup/S21-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S21.out，按图名替换段落）。
  S21-spc       18.6.3 节末：按式 (18.37) 模拟 20 次，比较监督主成分、lasso 与预条件化 lasso 的测试误差和选中的真基因数，约 4 分钟
  S21-survnull  18.6.3 节末：纯噪声生存数据上，先筛选后交叉验证与“最优切点”造成的假阳性
  S21-fdp       18.7.1 节末：BH 的错误发现比例 FDP 在独立与相关时的分布；不校正、Bonferroni、BH 的检出率与 FDP
全部为模拟数据，脚本里现算。"""
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
OK = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LOG = []
warnings.filterwarnings("ignore")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------- S21-spc
def sim1837(rng, n=100, p=5000):
    """式 (18.37)。n 为偶数时按原书的 1–50 / 51–100 分组，推广为前一半 / 后一半、四等分。"""
    i = np.arange(n)
    X = rng.standard_normal((n, p))
    X[:, :50] += np.where(i < n // 2, 3.0, 4.0)[:, None]
    q = n // 4
    grp = ((i // q) % 2 == 0)  # 1–25、51–75 为 True
    X[:, 50:250] += np.where(grp, 1.5, 5.5)[:, None]
    y = 2 * X[:, :50].mean(1) + 1.5 * rng.standard_normal(n)
    return X, y


def spc_fit(X, y, ks):
    """算法 18.1：按标准化的单变量回归系数取前 k 个特征，第一主成分做回归。返回各 k 的预测函数要素。"""
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    s = Xc.T @ yc / np.sqrt((Xc ** 2).sum(0))
    order = np.argsort(-np.abs(s))
    fits = {}
    for k in ks:
        idx = order[:k]
        U, d, Vt = np.linalg.svd(Xc[:, idx], full_matrices=False)
        u1, v1 = U[:, 0], Vt[0]
        g = u1 @ yc  # u1 单位长，最小二乘系数
        fits[k] = (idx, v1 / d[0], g)
    return xm, ym, fits


def spc_predict(model, X, k):
    xm, ym, fits = model
    idx, w, g = fits[k]
    return ym + g * ((X[:, idx] - xm[idx]) @ w)


def lasso_curve(X, y, Xt, yt, truth=50, n_alphas=300, eps=1e-3):
    from sklearn.linear_model import lasso_path
    xm, ym = X.mean(0), y.mean()
    _, coefs, _ = lasso_path(X - xm, y - ym, n_alphas=n_alphas, eps=eps)
    nz, err, tp = [], [], []
    for j in range(coefs.shape[1]):
        b = coefs[:, j]
        pred = ym + (Xt - xm) @ b
        nz.append(int((b != 0).sum()))
        err.append(np.mean((yt - pred) ** 2))
        tp.append(int((b[:truth] != 0).sum()))
    return np.array(nz), np.array(err), np.array(tp)


def at_sizes(nz, val, sizes):
    """各 size 处取路径上非零个数首次超过 size 之前的那一点（非零个数不超过 size）。
    路径没走到 size 就结束时（预条件化 lasso 的结局是 k 个基因的线性组合，路径到头），沿用最后一个模型。"""
    out = np.zeros(len(sizes))
    for a, s in enumerate(sizes):
        j = np.flatnonzero(nz > s)
        out[a] = val[max(j[0] - 1, 0)] if len(j) else val[-1]
    return out


def spc():
    say("== S21-spc")
    rng = np.random.default_rng(1806)
    R = 20
    ks = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300]
    sizes = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90]
    e_spc = np.zeros((R, len(ks)))
    tp_spc = np.zeros((R, len(ks)))
    e_pca = np.zeros(R)
    e_las, e_pre, tp_las, tp_pre, nz_las, nz_pre = (np.zeros((R, len(sizes))) for _ in range(6))
    e_true = np.zeros(R)
    kcv = []
    for r in range(R):
        X, y = sim1837(rng)
        Xt, yt = sim1837(rng, n=1000)
        m = spc_fit(X, y, ks + [5000])
        for a, k in enumerate(ks):
            e_spc[r, a] = np.mean((yt - spc_predict(m, Xt, k)) ** 2)
            tp_spc[r, a] = (m[2][k][0] < 50).sum()
        e_pca[r] = np.mean((yt - spc_predict(m, Xt, 5000)) ** 2)
        e_true[r] = np.mean((yt - 2 * Xt[:, :50].mean(1)) ** 2)
        # 5 折交叉验证选 k，再用全部训练数据的监督主成分拟合值作为新结局
        fold = rng.permutation(np.arange(len(y)) % 5)
        cv = np.zeros(len(ks))
        for f in range(5):
            tr, te = fold != f, fold == f
            mf = spc_fit(X[tr], y[tr], ks)
            for a, k in enumerate(ks):
                cv[a] += np.sum((y[te] - spc_predict(mf, X[te], k)) ** 2)
        k_best = ks[int(cv.argmin())]
        kcv.append(k_best)
        yhat = spc_predict(m, X, k_best)
        nz, err, tp = lasso_curve(X, y, Xt, yt)
        e_las[r], tp_las[r], nz_las[r] = at_sizes(nz, err, sizes), at_sizes(nz, tp, sizes), at_sizes(nz, nz, sizes)
        nz, err, tp = lasso_curve(X, yhat, Xt, yt, eps=1e-5)
        e_pre[r], tp_pre[r], nz_pre[r] = at_sizes(nz, err, sizes), at_sizes(nz, tp, sizes), at_sizes(nz, nz, sizes)
    say(f"  {R} 次模拟；测试集 1000 例。真模型（已知 y = 2 × 前 50 个基因的均值）的测试均方误差 {e_true.mean():.2f}（噪声方差 2.25）")
    say(f"  全部 5000 个基因的第一主成分：测试均方误差 {e_pca.mean():.2f}")
    for a, k in enumerate(ks):
        say(f"  监督主成分 k = {k:3d}：测试均方误差 {e_spc[:, a].mean():.2f}，前 k 个里真基因 {tp_spc[:, a].mean():.1f} 个")
    say(f"  交叉验证选出的 k（20 次）：{sorted(kcv)}")
    for a, s in enumerate(sizes):
        say(f"  非零至多 {s:3d} 个：lasso 测试均方误差 {e_las[:, a].mean():.2f}（实际非零 {nz_las[:, a].mean():.1f}，真基因 {tp_las[:, a].mean():.1f}），"
            f"预条件化 lasso {e_pre[:, a].mean():.2f}（实际非零 {nz_pre[:, a].mean():.1f}，真基因 {tp_pre[:, a].mean():.1f}）；"
            f"路径没走到该大小、沿用最后模型的模拟 {int((nz_pre[:, a] < s - 2).sum())} 次")
    say(f"  各法最低的平均测试均方误差：监督主成分 {e_spc.mean(0).min():.2f}（k = {ks[int(e_spc.mean(0).argmin())]}），"
        f"lasso {e_las.mean(0).min():.2f}，预条件化 lasso {e_pre.mean(0).min():.2f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axs[0]
    ax.plot(ks, e_spc.mean(0), "o-", ms=2.5, lw=1.1, color=OK[0], label="监督主成分")
    ax.plot(sizes, e_las.mean(0), "o-", ms=2.5, lw=1.1, color=OK[2], label="lasso")
    ax.plot(sizes, e_pre.mean(0), "o-", ms=2.5, lw=1.1, color=OK[6], label="预条件化 lasso")
    ax.axhline(e_pca.mean(), color="0.45", lw=0.8, ls="--")
    ax.text(300, e_pca.mean() + 0.04, "全部基因的主成分", ha="right", va="bottom", fontsize=6.5, color="0.4")
    ax.axhline(e_true.mean(), color="0.45", lw=0.8, ls=":")
    ax.text(300, e_true.mean() + 0.04, "真模型", ha="right", va="bottom", fontsize=6.5, color="0.4")
    ax.set_xlabel("模型中的基因数")
    ax.set_ylabel("测试均方误差（20 次平均）")
    ax.set_title("(a) 测试误差", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    ax = axs[1]
    ax.plot(ks, tp_spc.mean(0), "o-", ms=2.5, lw=1.1, color=OK[0], label="监督主成分（前 k 个）")
    ax.plot(sizes, tp_las.mean(0), "o-", ms=2.5, lw=1.1, color=OK[2], label="lasso")
    ax.plot(sizes, tp_pre.mean(0), "o-", ms=2.5, lw=1.1, color=OK[6], label="预条件化 lasso")
    ax.plot([0, 50], [0, 50], color="0.6", lw=0.7, ls="--")
    ax.axhline(50, color="0.6", lw=0.7, ls="--")
    ax.set_xlim(0, 300)
    ax.set_xlabel("模型中的基因数")
    ax.set_ylabel("其中真基因（1–50 号）的个数".replace("–", "-"))
    ax.set_title("(b) 选中的基因", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S21-spc")


# ---------------------------------------------------------------- S21-survnull
def cox_scores(X, time, event):
    """每个特征的单变量 Cox 得分检验 z = U/sqrt(I)（无结时间）。U 用风险集形式算，另返回鞅残差形式以便核对。"""
    o = np.argsort(-time)  # 时间从大到小，累加即得风险集
    Xs, ev = X[o], event[o]
    n = np.arange(1, len(time) + 1)[:, None]
    S1 = np.cumsum(Xs, 0) / n
    S2 = np.cumsum(Xs ** 2, 0) / n
    e = ev.astype(bool)
    U = (Xs[e] - S1[e]).sum(0)
    info = (S2[e] - S1[e] ** 2).sum(0)
    # 零模型的 Nelson–Aalen 累积风险与鞅残差 M_i = delta_i - Lambda(t_i)
    haz = ev / n[:, 0]
    Lam = np.cumsum(haz[::-1])[::-1]  # 按时间从小到大累加：Lambda(t_i) = sum_{t_k <= t_i} d_k / n_k
    M = ev - Lam
    U2 = Xs.T @ M
    return U / np.sqrt(info), U, U2


def cindex(time, event, risk):
    t, e, r = np.asarray(time), np.asarray(event, bool), np.asarray(risk)
    num = den = 0.0
    for i in np.flatnonzero(e):
        later = t > t[i]
        den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return num / den


def logrank_p(time, event, g):
    from scipy.stats import chi2
    o = np.argsort(time)
    t, e, g = time[o], event[o].astype(bool), g[o].astype(bool)
    n = len(t) - np.arange(len(t))
    n1 = np.cumsum(g[::-1])[::-1]
    O1 = (e & g).sum()
    E1 = (e * n1 / n).sum()
    V = (e * (n1 / n) * (1 - n1 / n)).sum()  # 无结时 (n - d)/(n - 1) = 1
    return chi2.sf((O1 - E1) ** 2 / V, 1)


def spc_risk(Xtr, ttr, etr, Xte, k):
    z = cox_scores(Xtr, ttr, etr)[0]
    idx = np.argsort(-np.abs(z))[:k]
    A = Xtr[:, idx] * np.sign(z[idx])  # 按得分符号翻转，使各基因与风险同向
    m = A.mean(0)
    v1 = np.linalg.svd(A - m, full_matrices=False)[2][0]
    if v1.sum() < 0:
        v1 = -v1
    return (Xte[:, idx] * np.sign(z[idx]) - m) @ v1


def survnull():
    say("== S21-survnull")
    rng = np.random.default_rng(1807)
    # 核对：U 的风险集形式与鞅残差内积形式
    X = rng.standard_normal((50, 3))
    t, c = rng.exponential(1, 50), rng.exponential(1 / 0.6, 50)
    _, U, U2 = cox_scores(X, np.minimum(t, c), (t <= c).astype(int))
    say(f"  核对：Cox 得分 U 的两种算法最大差 {np.abs(U - U2).max():.1e}")
    N, p, k, R = 160, 5000, 20, 50
    cw, cr = [], []
    for r in range(R):
        X = rng.standard_normal((N, p))
        t, c = rng.exponential(1, N), rng.exponential(1 / 0.6, N)
        time, event = np.minimum(t, c), (t <= c).astype(int)
        fold = rng.permutation(np.arange(N) % 10)
        z_all = cox_scores(X, time, event)[0]
        top = np.argsort(-np.abs(z_all))[:k]
        rw, rr = np.zeros(N), np.zeros(N)
        for f in range(10):
            tr, te = fold != f, fold == f
            # 错：先在全部数据上筛选，再交叉验证（只在训练折里算主成分）
            Xk = X[:, top] * np.sign(z_all[top])
            m = Xk[tr].mean(0)
            v1 = np.linalg.svd(Xk[tr] - m, full_matrices=False)[2][0]
            rw[te] = (Xk[te] - m) @ (v1 if v1.sum() > 0 else -v1)
            # 对：筛选也放进每一折
            rr[te] = spc_risk(X[tr], time[tr], event[tr], X[te], k)
        cw.append(cindex(time, event, rw))
        cr.append(cindex(time, event, rr))
    cw, cr = np.array(cw), np.array(cr)
    say(f"  纯噪声生存数据（N = {N}，p = {p}，删失约 37%），{R} 份：监督主成分取前 {k} 个基因，10 折交叉验证的 C 指数")
    say(f"    先筛选后交叉验证：中位数 {np.median(cw):.3f}（范围 {cw.min():.3f}–{cw.max():.3f}）；筛选放进每一折：中位数 {np.median(cr):.3f}（范围 {cr.min():.3f}–{cr.max():.3f}）")
    # 最优切点
    B = 2000
    pmed, pmin = np.zeros(B), np.zeros(B)
    for b in range(B):
        x = rng.standard_normal(N)
        t, c = rng.exponential(1, N), rng.exponential(1 / 0.6, N)
        time, event = np.minimum(t, c), (t <= c).astype(int)
        pmed[b] = logrank_p(time, event, x > np.median(x))
        cuts = np.quantile(x, np.linspace(0.1, 0.9, 33))
        pmin[b] = min(logrank_p(time, event, x > q) for q in cuts)
    say(f"  与生存无关的单个变量，{B} 次：按中位数二分，对数秩检验 P < 0.05 的比例 {np.mean(pmed < 0.05):.3f}；"
        f"在 10%–90% 分位数之间找使 P 最小的切点，最小 P < 0.05 的比例 {np.mean(pmin < 0.05):.3f}，< 0.01 的比例 {np.mean(pmin < 0.01):.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    bins = np.linspace(0.3, 0.9, 31)
    ax.hist(cw, bins=bins, color=OK[5], alpha=0.75, label="先筛选，再交叉验证")
    ax.hist(cr, bins=bins, color=OK[4], alpha=0.75, label="筛选放进每一折")
    ax.axvline(0.5, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("10 折交叉验证的 C 指数")
    ax.set_ylabel("数据份数（共 50）")
    ax.set_title("(a) 纯噪声数据上的“预后模型”", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax = axs[1]
    bins = np.linspace(0, 1, 21)
    ax.hist(pmed, bins=bins, color=OK[4], alpha=0.75, label="按中位数二分")
    ax.hist(pmin, bins=bins, color=OK[5], alpha=0.75, label="取 P 最小的切点")
    ax.axvline(0.05, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("对数秩检验的 P 值")
    ax.set_ylabel("次数（共 2000）")
    ax.set_title("(b) 与生存无关的变量找“最优切点”", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S21-survnull")


# ---------------------------------------------------------------- S21-fdp
def bh_reject(pv, q):
    M = len(pv)
    o = np.argsort(pv)
    ok = np.flatnonzero(pv[o] <= q * np.arange(1, M + 1) / M)
    rej = np.zeros(M, bool)
    if len(ok):
        rej[o[:ok[-1] + 1]] = True
    return rej


def make_z(rng, M, m1, mu, rho, block):
    w = rng.standard_normal(M // block).repeat(block)
    z = np.sqrt(rho) * w + np.sqrt(1 - rho) * rng.standard_normal(M)
    alt = np.zeros(M, bool)
    alt[rng.choice(M, m1, replace=False)] = True
    z[alt] += mu
    return z, alt


def fdp():
    from scipy.stats import norm
    say("== S21-fdp")
    rng = np.random.default_rng(1871)
    M, m1, q, R = 2000, 100, 0.1, 2000
    res = {}
    for lab, rho in (("独立", 0.0), ("块内相关 0.5", 0.5)):
        f, r_ = np.zeros(R), np.zeros(R)
        for r in range(R):
            z, alt = make_z(rng, M, m1, 3.0, rho, 100)
            rej = bh_reject(2 * norm.sf(np.abs(z)), q)
            V = (rej & ~alt).sum()
            r_[r] = rej.sum()
            f[r] = V / max(rej.sum(), 1)
        res[lab] = f
        say(f"  BH（α = {q}），M = {M}，非零效应 {m1} 个（均值 3），{lab}：平均 FDP {f.mean():.3f}（理论值 α·M0/M = {q * (M - m1) / M:.3f}），"
            f"FDP 的标准差 {f.std():.3f}，FDP > 0.2 的比例 {np.mean(f > 0.2):.3f}，FDP = 0 的比例 {np.mean(f == 0):.3f}；拒绝数中位数 {np.median(r_):.0f}")
    mus = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    meth = {"不校正（P < 0.05）": lambda pv: pv < 0.05, "Bonferroni（0.05）": lambda pv: pv < 0.05 / M, r"BH（$\alpha$ = 0.05）": lambda pv: bh_reject(pv, 0.05)}
    pw = {k: [] for k in meth}
    fd = {k: [] for k in meth}
    for mu in mus:
        acc = {k: ([], []) for k in meth}
        for r in range(300):
            z, alt = make_z(rng, M, m1, mu, 0.0, 100)
            pv = 2 * norm.sf(np.abs(z))
            for k, fn in meth.items():
                rej = fn(pv)
                acc[k][0].append((rej & alt).sum() / m1)
                acc[k][1].append((rej & ~alt).sum() / max(rej.sum(), 1))
        for k in meth:
            pw[k].append(np.mean(acc[k][0]))
            fd[k].append(np.mean(acc[k][1]))
    for k in meth:
        say(f"  {k}（独立）：效应均值 {mus} 时的检出比例 {np.round(pw[k], 3).tolist()}，平均 FDP {np.round(fd[k], 3).tolist()}")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axs[0]
    bins = np.linspace(0, 0.6, 31)
    ax.hist(res["独立"], bins=bins, color=OK[4], alpha=0.75, label="独立")
    ax.hist(res["块内相关 0.5"], bins=bins, color=OK[5], alpha=0.75, label="块内相关 0.5")
    ax.axvline(q * (M - m1) / M, color="0.3", lw=0.8, ls="--")
    ax.set_xlabel("单次研究的错误发现比例 FDP")
    ax.set_ylabel("次数（共 2000）")
    ax.set_title("(a) BH 控制的是 FDP 的平均", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    cols = dict(zip(meth, [OK[0], OK[2], OK[6]]))
    ax = axs[1]
    for k in meth:
        ax.plot(mus, pw[k], "o-", ms=2.5, lw=1.1, color=cols[k], label=k)
    ax.set_xlabel("非零效应的均值（z 尺度）")
    ax.set_ylabel("检出的真效应比例")
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) 检出率", fontsize=8.5)
    hl = ax.get_legend_handles_labels()
    ax = axs[2]
    for k in meth:
        ax.plot(mus, fd[k], "o-", ms=2.5, lw=1.1, color=cols[k])
    ax.axhline(0.05, color="0.4", lw=0.7, ls=":")
    ax.set_xlabel("非零效应的均值（z 尺度）")
    ax.set_ylabel("平均 FDP")
    ax.set_title("(c) 错误发现比例", fontsize=8.5)
    ax.legend(*hl, frameon=False, fontsize=6.5, loc="center right")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "S21-fdp")


FIGS = {"spc": spc, "survnull": survnull, "fdp": fdp}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S21.out"
    old = out.read_text().split("== S21-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S21-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S21-" + s for s in "\n".join(LOG).split("== S21-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
