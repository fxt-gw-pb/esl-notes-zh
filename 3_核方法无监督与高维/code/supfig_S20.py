"""S20（第 18 章 18.1–18.5 节）补充图。运行：python3 code/supfig_S20.py [图名 ...]（任意目录均可）。
输出 figures/sup/S20-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S20.out，按图名替换段落）。
  S20-ridge    18.1 节末：沿用图 18.1 的模拟设定，让 p 从 10 连续变到 1000，分别在训练集的 x 上和新的 x 上算误差，约 30 秒
  S20-nsc      18.2 节末：噪声基因越多，对角 LDA 越差；最近收缩质心用 Delta 把噪声基因去掉，约 30 秒
  S20-l1logit  18.4.1 节前（图 18.6 后）：可分的高维数据上，lambda 变小时误分类率不变而概率越来越极端；lasso 选出的基因不稳定，约 1 分钟
  S20-fused    18.4.2 节末：模拟拷贝数数据上的 lasso、全变差与融合 lasso 信号近似器，约 10 秒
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


# ---------------------------------------------------------------- S20-ridge
def ridge():
    """图 18.1 的设定：N = 100，特征两两相关 0.2，beta ~ N(0, I)，信噪比 2。两种“测试误差”都用公式算：
    新的 x（随机 X）：sigma^2 + (b - beta)' Sigma (b - beta) + (截距误差)^2；
    训练集的 x 上重新抽 y（固定 X，7.4 节的样本内误差）：sigma^2 + mean((yhat - f)^2)。"""
    say("== S20-ridge")
    rng = np.random.default_rng(1801)
    N, R = 100, 50
    ps = [10, 20, 40, 60, 80, 90, 95, 99, 100, 105, 110, 120, 150, 200, 300, 500, 1000]
    lams = np.r_[1e-3, np.logspace(-2, 4.5, 40)]
    pick = {l: int(np.argmin(np.abs(lams - l))) for l in (1e-3, 100, 1000)}
    err = {"rand": np.zeros((len(ps), R, len(lams))), "fix": np.zeros((len(ps), R, len(lams)))}
    dfs = np.zeros((len(ps), R, len(lams)))
    for a, p in enumerate(ps):
        for r in range(R):
            X = np.sqrt(0.8) * rng.standard_normal((N, p)) + np.sqrt(0.2) * rng.standard_normal((N, 1))
            beta = rng.standard_normal(p)
            s2 = (0.8 * beta @ beta + 0.2 * beta.sum() ** 2) / 2  # Var(E(Y|X)) / sigma^2 = 2
            f = X @ beta
            y = f + np.sqrt(s2) * rng.standard_normal(N)
            xm, ym = X.mean(0), y.mean()
            U, d, Vt = np.linalg.svd(X - xm, full_matrices=False)
            uy = U.T @ (y - ym)
            for b, lam in enumerate(lams):
                bh = Vt.T @ (d / (d ** 2 + lam) * uy)
                e = bh - beta
                err["rand"][a, r, b] = (s2 + 0.8 * e @ e + 0.2 * e.sum() ** 2 + (ym - xm @ bh) ** 2) / s2
                err["fix"][a, r, b] = (s2 + np.mean((ym + (X - xm) @ bh - f) ** 2)) / s2
                dfs[a, r, b] = (d ** 2 / (d ** 2 + lam)).sum()
    best = {k: v.mean(1).argmin(1) for k, v in err.items()}
    for a, p in enumerate(ps):
        say(f"  p = {p:4d}：相对误差中位数（固定 X / 新的 x）lambda = 0.001：{np.median(err['fix'][a, :, 0]):.2f} / {np.median(err['rand'][a, :, 0]):.2f}；"
            f"最优 lambda：{lams[best['fix'][a]]:.3g}（{np.median(err['fix'][a, :, best['fix'][a]]):.2f}，自由度 {dfs[a, :, best['fix'][a]].mean():.1f}）/ "
            f"{lams[best['rand'][a]]:.3g}（{np.median(err['rand'][a, :, best['rand'][a]]):.2f}，自由度 {dfs[a, :, best['rand'][a]].mean():.1f}）")
    for p in (20, 100, 1000):
        a = ps.index(p)
        say(f"  对照图 18.1，p = {p}：lambda = 0.001/100/1000 的相对误差中位数 固定 X "
            f"{[round(float(np.median(err['fix'][a, :, pick[l]])), 2) for l in pick]}，新的 x "
            f"{[round(float(np.median(err['rand'][a, :, pick[l]])), 2) for l in pick]}，平均自由度 "
            f"{[round(float(dfs[a, :, pick[l]].mean()), 1) for l in pick]}")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, k, tt in ((axs[0], "fix", r"(a) 在训练集的 $x$ 上算（与图 18.1 一致）"), (axs[1], "rand", r"(b) 在新的 $x$ 上算")):
        for lab, l, col in ((r"$\lambda = 0.001$", 1e-3, OK[5]), (r"$\lambda = 100$", 100, OK[0]), (r"$\lambda = 1000$", 1000, OK[2])):
            ax.plot(ps, np.median(err[k][:, :, pick[l]], 1), "o-", ms=2.3, lw=1, color=col, label=lab)
        ax.plot(ps, [np.median(err[k][a, :, best[k][a]]) for a in range(len(ps))], "k-", lw=1.4, label=r"各 $p$ 的最优 $\lambda$")
        ax.axhline(3, color="0.5", lw=0.7, ls="--")
        ax.axvline(99, color="0.6", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([1, 1.5, 2, 3, 5, 10, 30, 100])
        ax.set_yticklabels(["1", "1.5", "2", "3", "5", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_xlabel("特征个数 p（N = 100）")
        ax.set_title(tt, fontsize=8.5)
    axs[0].set_ylabel("相对误差（中位数）")
    axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    axs[1].text(12, 3.35, "只用均值预测", fontsize=6.5, color="0.4")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "S20-ridge")


# ---------------------------------------------------------------- S20-nsc
def nsc_fit(X, g, K):
    N = len(g)
    Nk = np.bincount(g, minlength=K)
    cent = np.array([X[g == k].mean(0) for k in range(K)])
    xbar = X.mean(0)
    s = np.sqrt(((X - cent[g]) ** 2).sum(0) / (N - K))
    s0 = np.median(s)
    mk = np.sqrt(1 / Nk - 1 / N)
    d = (cent - xbar) / (mk[:, None] * (s + s0)[None, :])
    return dict(xbar=xbar, s=s, s0=s0, mk=mk, d=d, prior=Nk / N)


def nsc_predict(f, X, delta):
    dd = np.sign(f["d"]) * np.maximum(np.abs(f["d"]) - delta, 0)
    cent = f["xbar"] + f["mk"][:, None] * (f["s"] + f["s0"])[None, :] * dd
    sc = (f["s"] + f["s0"]) ** 2
    delta_k = -(((X[:, None, :] - cent[None]) ** 2) / sc).sum(-1) + 2 * np.log(f["prior"])
    keep = int((np.abs(dd) > 0).any(0).sum())
    return delta_k.argmax(1), keep


def dlda_predict(X, g, Xt, K):
    N = len(g)
    cent = np.array([X[g == k].mean(0) for k in range(K)])
    s2 = ((X - cent[g]) ** 2).sum(0) / (N - K)
    pri = np.bincount(g, minlength=K) / N
    dk = -(((Xt[:, None, :] - cent[None]) ** 2) / s2).sum(-1) + 2 * np.log(pri)
    return dk.argmax(1)


def make_classes(rng, nk, p, K=4, ninf=10, mu=1.0):
    g = np.repeat(np.arange(K), nk)
    X = rng.standard_normal((len(g), p))
    for k in range(K):
        X[g == k, k * ninf:(k + 1) * ninf] += mu
    return X, g


def nsc_cv(X, g, K, deltas, folds=5, rng=None):
    idx = rng.permutation(len(g))
    fold = np.empty(len(g), int)
    for k in range(K):  # 按类分层
        ii = idx[g[idx] == k]
        fold[ii] = np.arange(len(ii)) % folds
    err = np.zeros(len(deltas))
    for f in range(folds):
        tr, te = fold != f, fold == f
        fit = nsc_fit(X[tr], g[tr], K)
        for j, dl in enumerate(deltas):
            err[j] += (nsc_predict(fit, X[te], dl)[0] != g[te]).sum()
    return err / len(g)


def nsc():
    say("== S20-nsc")
    rng = np.random.default_rng(1802)
    K, nk, ninf = 4, 12, 10
    ps = [40, 100, 200, 500, 1000, 2000, 5000, 10000]
    R = 20
    res = {m: np.zeros((len(ps), R)) for m in ("dlda", "nsc", "oracle")}
    kept = np.zeros((len(ps), R))
    for a, p in enumerate(ps):
        for r in range(R):
            X, g = make_classes(rng, nk, p, K, ninf)
            Xt, gt = make_classes(rng, 50, p, K, ninf)
            res["dlda"][a, r] = (dlda_predict(X, g, Xt, K) != gt).mean()
            res["oracle"][a, r] = (dlda_predict(X[:, :K * ninf], g, Xt[:, :K * ninf], K) != gt).mean()
            fit = nsc_fit(X, g, K)
            deltas = np.linspace(0, np.abs(fit["d"]).max(), 31)[:-1]
            cv = nsc_cv(X, g, K, deltas, rng=rng)
            j = np.flatnonzero(cv == cv.min())[-1]  # 并列时取较大的 Delta（基因更少）
            pr, kp = nsc_predict(fit, Xt, deltas[j])
            res["nsc"][a, r] = (pr != gt).mean()
            kept[a, r] = kp
        say(f"  p = {p:5d}：测试误差均值 对角 LDA {res['dlda'][a].mean():.3f}，最近收缩质心 {res['nsc'][a].mean():.3f}"
            f"（保留基因数中位数 {np.median(kept[a]):.0f}），只用 40 个有用基因的对角 LDA {res['oracle'][a].mean():.3f}")
    # 一份 p = 2000 的数据：Delta 路径
    p = 2000
    X, g = make_classes(rng, nk, p, K, ninf)
    Xt, gt = make_classes(rng, 50, p, K, ninf)
    fit = nsc_fit(X, g, K)
    deltas = np.linspace(0, np.abs(fit["d"]).max(), 41)[:-1]
    cv = nsc_cv(X, g, K, deltas, rng=rng)
    tr_err, te_err, nkeep = [], [], []
    for dl in deltas:
        tr_err.append((nsc_predict(fit, X, dl)[0] != g).mean())
        pr, kp = nsc_predict(fit, Xt, dl)
        te_err.append((pr != gt).mean())
        nkeep.append(kp)
    j = np.flatnonzero(cv == cv.min())[-1]
    say(f"  p = 2000 的一份数据：CV 选 Delta = {deltas[j]:.2f}，保留 {nkeep[j]} 个基因，测试误差 {te_err[j]:.3f}；"
        f"Delta = 0 时测试误差 {te_err[0]:.3f}")
    dd = np.sign(fit["d"]) * np.maximum(np.abs(fit["d"]) - deltas[j], 0)
    sel = np.flatnonzero((np.abs(dd) > 0).any(0))
    say(f"  其中有用基因 {int((sel < K * ninf).sum())} 个（共 {K * ninf} 个）")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    for m, lab, col in (("dlda", "对角 LDA（全部基因）", OK[5]), ("nsc", r"最近收缩质心（CV 选 $\Delta$）", OK[4]),
                        ("oracle", "对角 LDA（只用 40 个有用基因）", "0.5")):
        ax.plot(ps, res[m].mean(1), "o-" if m != "oracle" else "--", ms=2.5, lw=1.1, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("基因个数 p（其中有用的 40 个）")
    ax.set_ylabel("测试误分类率")
    ax.set_ylim(0, None)
    ax.set_title("(a) 噪声基因越多，对角 LDA 越差", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax = axs[1]
    ax.plot(deltas, tr_err, color=OK[0], lw=1.1, label="训练")
    ax.plot(deltas, cv, color=OK[6], lw=1.1, label="5 折交叉验证")
    ax.plot(deltas, te_err, color=OK[2], lw=1.1, label="测试")
    ax.axvline(deltas[j], color="0.6", lw=0.7, ls=":")
    ax.set_xlabel(r"收缩量 $\Delta$")
    ax.set_ylabel("误分类率")
    ax.set_title("(b) p = 2000 的一份数据（类比图 18.4 上图）", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    top = ax.secondary_xaxis("top")
    bt = [b for b in (0, 0.5, 1.0, 1.5, 2.0, 2.5) if b <= deltas[-1]]
    top.set_xticks(bt)  # 与下方横轴的刻度对齐，标该处保留的基因数
    top.set_xticklabels([str(nkeep[int(np.argmin(np.abs(deltas - b)))]) for b in bt], fontsize=6.5)
    top.set_xlabel("保留的基因数", fontsize=7)
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S20-nsc")


# ---------------------------------------------------------------- S20-l1logit
def make_logit(rng, n, p, blocks=4, bs=5, rho=0.8, mu=1.2):
    """两类各半；有用基因分 4 组、每组 5 个，组内相关 0.8，两类均值差 mu；其余为独立噪声基因。"""
    y = np.repeat([0, 1], n // 2)
    X = rng.standard_normal((n, p))
    for b in range(blocks):
        z = rng.standard_normal((n, 1))
        X[:, b * bs:(b + 1) * bs] = np.sqrt(rho) * z + np.sqrt(1 - rho) * X[:, b * bs:(b + 1) * bs]
    X[:, :blocks * bs] += np.where(y[:, None] == 1, mu / 2, -mu / 2)
    return X, y


def fit_l1(X, y, C):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(penalty="l1", C=C, solver="liblinear", intercept_scaling=100, max_iter=20000, tol=1e-8,
                           random_state=0)
    return m.fit(X, y)


def calib_slope(y, p):
    from sklearn.linear_model import LogisticRegression
    lp = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    m = LogisticRegression(penalty=None, max_iter=1000).fit(lp[:, None], y)
    return m.coef_[0, 0]


def l1logit():
    say("== S20-l1logit")
    rng = np.random.default_rng(1804)
    n, p, R = 40, 2000, 20
    Cs = np.logspace(-1, 2, 16)  # lambda = 1/C 从 10 到 0.01；更小时 liblinear 不收敛
    mis, dev, cal, nz, sep = (np.full((R, len(Cs)), np.nan) for _ in range(5))
    for r in range(R):
        X, y = make_logit(rng, n, p)
        Xt, yt = make_logit(rng, 2000, p)
        for j, C in enumerate(Cs):
            m = fit_l1(X, y, C)
            pt = np.clip(m.predict_proba(Xt)[:, 1], 1e-15, 1 - 1e-15)
            mis[r, j] = ((pt > 0.5) != yt).mean()
            dev[r, j] = -2 * np.mean(yt * np.log(pt) + (1 - yt) * np.log(1 - pt))
            nz[r, j] = (m.coef_ != 0).sum()
            sep[r, j] = ((m.predict_proba(X)[:, 1] > 0.5) == y).all()
            if 0.02 < pt.mean() < 0.98 and nz[r, j] > 0:
                cal[r, j] = calib_slope(yt, pt)
    lam = 1 / Cs
    for j in range(0, len(Cs), 3):
        say(f"  lambda = 1/C = {lam[j]:.3g}：非零系数 {np.median(nz[:, j]):.0f}，训练集完全分开的比例 {sep[:, j].mean():.2f}，"
            f"测试误分类 {mis[:, j].mean():.3f}，测试偏差 {dev[:, j].mean():.3f}，校准斜率中位数 {np.nanmedian(cal[:, j]):.2f}")
    # 一份数据：5 折 CV（偏差）选 C，再在 100 个自助样本上重拟合
    from sklearn.model_selection import StratifiedKFold
    X, y = make_logit(rng, n, p)
    cvdev = np.zeros(len(Cs))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=3).split(X, y):
        for j, C in enumerate(Cs):
            pt = np.clip(fit_l1(X[tr], y[tr], C).predict_proba(X[te])[:, 1], 1e-15, 1 - 1e-15)
            cvdev[j] += -2 * np.sum(y[te] * np.log(pt) + (1 - y[te]) * np.log(1 - pt))
    jb = int(cvdev.argmin())
    m0 = fit_l1(X, y, Cs[jb])
    sel0 = np.flatnonzero(m0.coef_[0])
    B = 100
    cnt = np.zeros(p)
    nsel = []
    for b in range(B):
        while True:
            ii = rng.integers(0, n, n)
            if 0 < y[ii].sum() < n:
                break
        c = fit_l1(X[ii], y[ii], Cs[jb]).coef_[0] != 0
        cnt += c
        nsel.append(c.sum())
    freq = cnt / B
    say(f"  一份数据：CV（偏差）选 lambda = {lam[jb]:.3g}，全数据上选出 {len(sel0)} 个基因，其中有用基因 {int((sel0 < 20).sum())} 个；"
        f"自助样本每次选出 {np.median(nsel):.0f} 个（中位数）")
    say("  20 个有用基因的入选频率：", np.round(freq[:20], 2).tolist())
    top_noise = np.argsort(-freq[20:])[:10] + 20
    say("  入选最多的 10 个噪声基因的频率：", np.round(freq[top_noise], 2).tolist(),
        f"；入选频率 ≥ 0.5 的基因 {int((freq >= 0.5).sum())} 个，其中有用 {int((freq[:20] >= 0.5).sum())} 个".replace("≥", ">="))

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    x = np.log10(lam)
    ax = axs[0]
    ax.plot(x, mis.mean(0), color=OK[2], lw=1.2, label="测试误分类率")
    ax.set_xlabel(r"$\log_{10}\lambda$（越往右惩罚越小）")
    ax.set_ylabel("测试误分类率", color=OK[2])
    ax.set_ylim(0, 0.5)
    ax2 = ax.twinx()
    ax2.plot(x, dev.mean(0), color=OK[5], lw=1.2)
    ax2.set_ylabel("测试偏差（每例）", color=OK[5])
    ax2.grid(False)
    ax.set_title("(a) 误分类率不变，偏差变大", fontsize=8.5)
    ax.set_xticks([1, 0, -1, -2])
    ax.invert_xaxis()
    ax = axs[1]
    ax.plot(x, np.nanmedian(cal, 0), color=OK[4], lw=1.2)
    ax.axhline(1, color="0.5", ls="--", lw=0.7)
    ax.set_xlabel(r"$\log_{10}\lambda$（越往右惩罚越小）")
    ax.set_ylabel("校准斜率（中位数）")
    ax.set_title("(b) 概率越来越极端", fontsize=8.5)
    ax.set_xticks([1, 0, -1, -2])
    ax.invert_xaxis()
    ax = axs[2]
    show = np.r_[np.arange(20), top_noise]
    ax.bar(np.arange(30), freq[show], color=[OK[4]] * 20 + [OK[0]] * 10, width=0.75)
    ax.axhline(0.5, color="0.5", ls=":", lw=0.7)
    ax.set_xticks([9.5, 24.5])
    ax.set_xticklabels(["20 个有用基因\n（四组，组内相关 0.8）", "入选最多的\n10 个噪声基因"], fontsize=6.5)
    ax.set_ylabel("100 次自助抽样中的入选频率")
    ax.set_ylim(0, 1)
    ax.set_title("(c) lasso 选出的基因不稳定", fontsize=8.5)
    fig.tight_layout(w_pad=1.6)
    sp.save(fig, OUT / "S20-l1logit")


# ---------------------------------------------------------------- S20-fused
def tv_denoise(y, lam, iters=20000):
    """min_b 1/2 ||y - b||^2 + lam * sum |b_{i+1} - b_i|：对偶问题上的 FISTA（盒约束 |u| <= lam）。"""
    def Dt(u):
        return np.r_[-u[0], u[:-1] - u[1:], u[-1]]
    u = np.zeros(len(y) - 1)
    v, t = u.copy(), 1.0
    for _ in range(iters):
        b = y - Dt(v)
        un = np.clip(v + 0.25 * np.diff(b), -lam, lam)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = un + (t - 1) / tn * (un - u)
        u, t = un, tn
    b = y - Dt(u)
    gap = 0.5 * np.sum((y - b) ** 2) + lam * np.abs(np.diff(b)).sum() - (0.5 * y @ y - 0.5 * b @ b)
    return b, gap


def soft(x, a):
    return np.sign(x) * np.maximum(np.abs(x) - a, 0)


def fused():
    say("== S20-fused")
    rng = np.random.default_rng(1842)
    N = 600
    truth = np.zeros(N)
    truth[80:140] = 1.0
    truth[300:318] = -0.9
    truth[450:470] = 0.7
    truth[520:523] = 1.2
    y = truth + 0.45 * rng.standard_normal(N)
    # 按式 (18.24) 的尺度：sum (y - b)^2 + l1 sum|b| + l2 sum|db|，等价于 1/2 尺度下 l1/2、l2/2
    l1s = np.linspace(0, 3, 31)
    l2s = np.r_[0, np.logspace(-1, 1.5, 26)]
    tvg = {l2: (tv_denoise(y, l2 / 2) if l2 > 0 else (y.copy(), 0.0)) for l2 in l2s}
    tv = {l2: v[0] for l2, v in tvg.items()}
    mse = np.array([[np.mean((soft(tv[l2], l1 / 2) - truth) ** 2) for l1 in l1s] for l2 in l2s])
    i_lasso = mse[0].argmin()
    i_tv = mse[:, 0].argmin()
    i2, i1 = np.unravel_index(mse.argmin(), mse.shape)
    fits = {"lasso": soft(y, l1s[i_lasso] / 2), "tv": tv[l2s[i_tv]], "fused": soft(tv[l2s[i2]], l1s[i1] / 2)}
    pars = {"lasso": (l1s[i_lasso], 0), "tv": (0, l2s[i_tv]), "fused": (l1s[i1], l2s[i2])}
    for k, f in fits.items():
        say(f"  {k}：lambda1 = {pars[k][0]:.2f}，lambda2 = {pars[k][1]:.3g}（式 (18.24) 的尺度，按与真值的均方误差在网格上选）；"
            f"均方误差 {np.mean((f - truth) ** 2):.4f}，非零 {int((np.abs(f) > 1e-6).sum())} 个（真值 {int((truth != 0).sum())} 个），"
            f"跳变 {int((np.abs(np.diff(f)) > 1e-6).sum())} 处（真值 {int((np.diff(truth) != 0).sum())} 处）")
    # 核对：全变差去噪的对偶间隙（原问题值减对偶值，应接近 0）；软阈值一步是 Friedman 等（2007）的结论
    gaps = [tvg[l2][1] for l2 in l2s if l2 > 0]
    say(f"  核对：全变差去噪的对偶间隙最大 {max(gaps):.1e}（数据拟合项 ½‖y − b‖² 约 {0.5 * np.sum((y - tv[l2s[i2]]) ** 2):.0f}）")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex=True, sharey=True)
    titles = {"data": "(a) 数据与真值", "lasso": r"(b) 只用 lasso 惩罚（$\lambda_2 = 0$）",
              "tv": r"(c) 只惩罚相邻差（$\lambda_1 = 0$）", "fused": "(d) 融合 lasso：两项都用"}
    for ax, k in zip(axs.ravel(), ("data", "lasso", "tv", "fused")):
        ax.scatter(np.arange(N), y, s=2, color="0.7", lw=0)
        ax.plot(truth, color=OK[4], lw=0.9, ls="--" if k != "data" else "-")
        if k != "data":
            ax.plot(fits[k], color=OK[5], lw=1.1)
        ax.axhline(0, color="0.4", lw=0.4)
        ax.set_title(titles[k], fontsize=8.5)
    for ax in axs[1]:
        ax.set_xlabel("基因在染色体上的位置")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\log_2$ 拷贝数比")
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    sp.save(fig, OUT / "S20-fused")


FIGS = {"ridge": ridge, "nsc": nsc, "l1logit": l1logit, "fused": fused}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S20.out"
    old = out.read_text().split("== S20-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S20-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S20-" + s for s in "\n".join(LOG).split("== S20-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
