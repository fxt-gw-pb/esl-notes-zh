"""S18（第 14 章 14.4–14.7 节）补充图。运行：python3 code/supfig_S18.py [图名 ...]（任意目录均可）。
输出 figures/sup/S18-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S18.out，按图名替换段落）。
  S18-spectral  14.5.3 节末：谱聚类的近邻数 k、特征值间隙与归一化 Laplacian（图 14.29 的三环数据），约 20 秒
  S18-kpca      14.5.4 节图 14.30 后：把核主成分拉回原平面看等高线，约 10 秒
  S18-nmfgeom   14.6.1 节末：同一份三成分数据上的 PCA、K 均值、NMF 与原型分析（单纯形上的几何），约 10 秒
  S18-icarot    14.7.2 节：白化以后，方差对旋转一视同仁，负熵却能认出源的方向，约 5 秒
全部为模拟数据，脚本里现算。"""
import sys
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


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rings(n=(150, 150, 150), radii=(1.0, 2.8, 5.0), sd=0.25, seed=1429):
    """图 14.29 的数据：角度均匀，半径 1、2.8、5，加 sd = 0.25 的 Gaussian 噪声。"""
    rng = np.random.default_rng(seed)
    X, g = [], []
    for k, (m, r) in enumerate(zip(n, radii)):
        t = rng.uniform(0, 2 * np.pi, m)
        X.append(np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, sd, (m, 2)))
        g.append(np.full(m, k))
    return np.vstack(X), np.concatenate(g)


def sqdist(A, B):
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)


# ---------------------------------------------------------------- S18-spectral
def knn_graph(X, k, c=2.0, mode="or", binary=False):
    """原书的定义：i 在 i' 的 k 近邻中，“或”反之，就连边，权重 exp(-d^2/c)。mode="and" 要求互为近邻；binary 用 0/1 权重。"""
    D = sqdist(X, X)
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, axis=1)[:, :k]
    A = np.zeros_like(D, dtype=bool)
    A[np.repeat(np.arange(len(X)), k), nb.ravel()] = True
    A = (A | A.T) if mode == "or" else (A & A.T)
    np.fill_diagonal(D, 0)
    return np.where(A, 1.0 if binary else np.exp(-D / c), 0.0)


def spec_embed(W, m=3, normalized=False):
    from scipy.linalg import eigh
    g = np.maximum(W.sum(1), 1e-12)
    L = np.diag(g) - W
    if normalized:                     # L~ = I - G^{-1} W 的特征向量，等价于广义问题 L v = lambda G v
        val, vec = eigh(L, np.diag(g))
    else:
        val, vec = eigh(L)
    return val, vec[:, :m]


def spectral():
    from scipy.sparse.csgraph import connected_components
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score as ari
    say("== S18-spectral")
    X, g = rings()
    ks = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 449]
    res = {}
    for nm, (XX, gg) in {"等量": (X, g)}.items():
        for norm in (False, True):
            a = []
            for k in ks:
                W = knn_graph(XX, min(k, len(XX) - 1))
                ncc = connected_components(W > 0)[0]
                val, Z = spec_embed(W, 3, norm)
                lab = KMeans(3, n_init=20, random_state=0).fit_predict(Z)
                a.append((k, ari(gg, lab), ncc))
            res[(nm, norm)] = np.array(a)
            say(f"  {nm}，{'归一化' if norm else '未归一化'} L：" + "，".join(f"k={int(k)}: ARI {s:.2f}（连通分量 {int(c)}）" for k, s, c in a))
    # 原书说 k 取 5–200 都好；换几种做法核对 k 大时的结果
    from sklearn.cluster import SpectralClustering
    rc = lambda W, lab: sum(W[np.ix_(lab == q, lab != q)].sum() / (lab == q).sum() for q in np.unique(lab))
    for k in (15, 30):
        W = knn_graph(X, k)
        lab = KMeans(3, n_init=20, random_state=0).fit_predict(spec_embed(W, 3)[1])
        say(f"  k = {k}：按 RatioCut（切断的边权重按类大小折算）真实三环 {rc(W, g):.3f}，谱聚类的结果 {rc(W, lab):.3f}")
    for desc, kw in (("互为近邻才连边", dict(mode="and")), ("0/1 权重", dict(binary=True)), ("c = 0.5", dict(c=0.5))):
        say(f"  {desc}：" + "，".join(f"k={k} ARI {ari(g, KMeans(3, n_init=20, random_state=0).fit_predict(spec_embed(knn_graph(X, k, **kw), 3)[1])):.2f}" for k in (10, 30, 100, 200)))
    say("  scikit-learn SpectralClustering（近邻图，归一化）：" + "，".join(
        f"k={k} ARI {ari(g, SpectralClustering(3, affinity='nearest_neighbors', n_neighbors=k, random_state=0).fit_predict(X)):.2f}" for k in (10, 30, 100, 200)))
    eig = {}
    for k in (3, 10, 30):
        val, _ = spec_embed(knn_graph(X, k), 15)
        eig[k] = val[:15]
        say(f"  k = {k}：最小的 6 个特征值 " + " ".join(f"{v:.3g}" for v in val[:6]))
    # ---- 画图 ----
    fig = plt.figure(figsize=(6.6, 4.9))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1], hspace=0.42, wspace=0.9)
    gsb = gs[1, :].subgridspec(1, 2, wspace=0.42)   # 下排单独留宽一点的间距，免得 (e) 的纵轴标签贴着 (d)
    mk = ["o", "s", "^"]
    for j, k in enumerate((3, 10, 30)):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        W = knn_graph(X, k)
        A = np.triu(W > 0, 1)
        ii, jj = np.nonzero(A)
        cross = g[ii] != g[jj]
        from matplotlib.collections import LineCollection
        seg = np.stack([X[ii], X[jj]], 1)
        ax.add_collection(LineCollection(seg[~cross], colors="0.75", linewidths=0.3, zorder=1))
        ax.add_collection(LineCollection(seg[cross], colors=OK[6], linewidths=0.35 if k > 10 else 0.7, alpha=0.45 if k > 10 else 1, zorder=2))
        _, Z = spec_embed(W, 3)
        lab = KMeans(3, n_init=20, random_state=0).fit_predict(Z)
        for r in range(3):
            for c in range(3):
                s = (g == r) & (lab == c)
                ax.scatter(X[s, 0], X[s, 1], s=5, marker=mk[r], c=[OK[[0, 4, 2][c]]], lw=0, zorder=3)
        ncc = connected_components(W > 0)[0]
        ax.set_title(f"({'abc'[j]}) k = {k}：{ncc} 块，跨环边 {int(cross.sum())} 条", fontsize=8.5)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(-6.2, 6.2); ax.set_ylim(-6.2, 6.2)
        ax.text(0.5, -0.06, f"ARI = {ari(g, lab):.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax = fig.add_subplot(gsb[0])
    for norm, ls, col, nm in ((False, "-", OK[4], "未归一化 $\\mathbf{L}$"), (True, "--", OK[6], "归一化 $\\tilde{\\mathbf{L}}$")):
        a = res[("等量", norm)]
        ax.plot(a[:, 0], a[:, 1], ls, marker="o", ms=3, color=col, label=nm)
    ax.axvspan(4.6, 11, color="0.9", zorder=0)
    ax.set_xscale("log"); ax.set_xlabel("近邻数 k"); ax.set_ylabel("与真实三环的一致程度（ARI）")
    ax.set_ylim(-0.05, 1.08)
    ax.text(7.1, 0.5, "能分开", ha="center", fontsize=8, color="0.35")
    ax.text(1.5, 0.97, "图碎成\n多块", ha="left", va="top", fontsize=7.5, color="0.35")
    ax.text(80, 0.82, "环与环之间搭桥", ha="center", fontsize=8, color="0.35")
    ax.legend(loc="center right", frameon=False, fontsize=7.5, bbox_to_anchor=(1.0, 0.45))
    ax.set_title("(d) 结果随 k 的变化（c = 2）", fontsize=8.5)
    ax = fig.add_subplot(gsb[1])
    FL = 1e-4
    for k, col, m in ((3, OK[0], "o"), (10, OK[4], "s"), (30, OK[5], "^")):
        ax.plot(np.arange(1, 16), np.maximum(eig[k], FL), marker=m, ms=3, color=col, label=f"k = {k}")
    ax.set_yscale("log"); ax.set_ylim(FL / 2, 60)
    ax.set_yticks([FL, 1e-2, 1]); ax.set_yticklabels(["≈0", "0.01", "1"])
    ax.set_xlabel("特征值的序号（从小到大）"); ax.set_ylabel("$\\mathbf{L}$ 的特征值（对数刻度）")
    ax.set_xticks([1, 3, 5, 10, 15]); ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, handlelength=1.5, columnspacing=0.8)
    ax.set_title("(e) 最小的 15 个特征值", fontsize=8.5)
    sp.save(fig, OUT / "S18-spectral")
    return res, eig


# ---------------------------------------------------------------- S18-icarot
def icarot():
    say("== S18-icarot")
    rng = np.random.default_rng(1472)
    N, th0 = 2000, np.deg2rad(35)
    R = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])
    srcs = {"Gaussian": rng.normal(size=(N, 2)),
            "均匀": rng.uniform(-np.sqrt(3), np.sqrt(3), (N, 2)),
            "Laplace": rng.laplace(0, 1 / np.sqrt(2), (N, 2))}
    G = lambda u: np.log(np.cosh(u))
    EGz = np.mean(G(np.random.default_rng(1).normal(size=2_000_000)))
    th = np.deg2rad(np.arange(0, 180, 1.0))
    out = {}
    for nm, S in srcs.items():
        Xm = S @ R.T                                    # 混合：X = A S，A 是旋转 35 度
        Xc = Xm - Xm.mean(0)
        ev, V = np.linalg.eigh(np.cov(Xc.T, bias=True))
        Xw = Xc @ V @ np.diag(ev ** -0.5) @ V.T         # 对称白化：样本协方差恰为 I
        Y = Xw @ np.c_[np.cos(th), np.sin(th)].T        # 每列是一个方向上的投影
        var = Y.var(0)
        J = (G(Y).mean(0) - EGz) ** 2
        out[nm] = (Xw, var, J)
        say(f"  {nm}：投影方差 {var.min():.4f}–{var.max():.4f}；负熵近似最大在 {np.rad2deg(th[J.argmax()]):.0f} 度"
            f"（{J.max():.2e}），最小 {J.min():.2e}；35 度与 80 度处 {J[35]:.2e}、{J[80]:.2e}")
    # ---- 画图 ----
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1, 1.25, 1.25], "wspace": 0.42})
    ax = axs[0]
    Xg, Xu = out["Gaussian"][0], out["均匀"][0]
    ax.scatter(Xg[:600, 0], Xg[:600, 1], s=2, c="0.65", lw=0, label="Gaussian 源")
    ax.scatter(Xu[:600, 0], Xu[:600, 1], s=2, c=OK[4], lw=0, label="均匀源")
    for a in (35, 125):
        r = np.deg2rad(a)
        ax.plot([-3 * np.cos(r), 3 * np.cos(r)], [-3 * np.sin(r), 3 * np.sin(r)], color=OK[5], lw=0.9)
        ax.text(2.2 * np.cos(r) - 0.42 * np.sin(r), 2.2 * np.sin(r) + 0.42 * np.cos(r), f"{a}°", color=OK[5], fontsize=7.5, ha="center", va="center")   # 沿法线方向挪开，不压线
    ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.set_title("(a) 白化后的数据", fontsize=8.5)
    deg = np.rad2deg(th)
    sty = {"Gaussian": ("0.55", "-"), "均匀": (OK[4], "-"), "Laplace": (OK[0], "--")}
    for nm, (Xw, var, J) in out.items():
        col, ls = sty[nm]
        lb = nm + ("源" if nm == "均匀" else " 源")
        axs[1].plot(deg, var, ls, color=col, label=lb)
        axs[2].plot(deg, J * 1e3, ls, color=col, label=lb)
    axs[1].set_ylim(0.9, 1.1); axs[1].set_ylabel("投影的方差")
    axs[1].set_title("(b) 方差：每个方向都一样", fontsize=8.5)
    axs[2].set_ylabel("负熵近似 (14.87)（$\\times 10^{-3}$）")
    axs[2].set_title("(c) 负熵：在源的方向上最大", fontsize=8.5)
    for ax in axs[1:]:
        ax.set_xlim(0, 180); ax.set_xticks([0, 35, 80, 125, 170]); ax.set_xlabel("投影方向的角度（度）")
        for a in (35, 125):
            ax.axvline(a, color=OK[5], lw=0.6, ls=":")
    axs[1].legend(frameon=False, fontsize=7, loc="upper right")
    sp.save(fig, OUT / "S18-icarot")
    return out, th, EGz


# ---------------------------------------------------------------- S18-kpca
def kpca():
    say("== S18-kpca")
    X, g = rings()
    N = len(X)
    xs = np.linspace(-6.5, 6.5, 131)
    GX, GY = np.meshgrid(xs, xs)
    grid = np.c_[GX.ravel(), GY.ravel()]
    fields, zs = [], []
    # 线性 PCA：第一主成分函数 v1^T (x - xbar)
    xb = X.mean(0)
    v1 = np.linalg.svd(X - xb, full_matrices=False)[2][0]
    fields.append((grid - xb) @ v1); zs.append((X - xb) @ v1)
    for c in (2.0, 10.0):
        K = np.exp(-sqdist(X, X) / c)
        H = np.eye(N) - 1.0 / N
        Kt = H @ K @ H
        val, U = np.linalg.eigh(Kt)
        val, U = val[::-1], U[:, ::-1]
        d = np.sqrt(np.clip(val[:3], 0, None))
        alpha = U[:, 0] / d[0]                          # alpha_j1 = u_j1 / d_1
        Kg = np.exp(-sqdist(grid, X) / c)
        Kgt = Kg - K.mean(0)[None, :] - Kg.mean(1)[:, None] + K.mean()   # 新点的中心化核向量
        fields.append(Kgt @ alpha); zs.append(Kt @ alpha)
        share = val[:5] / val[val > 0].sum()
        say(f"  c = {c:g}：前 5 个特征值占比 " + " ".join(f"{s:.3f}" for s in share))
    r = np.hypot(X[:, 0], X[:, 1])
    z = zs[2]
    res = z - np.polyval(np.polyfit(r, z, 2), r)
    say(f"  c = 10 第一主成分与半径的相关 {np.corrcoef(z, r)[0, 1]:+.2f}；去掉半径的二次函数后，残差与 x1、x2 的相关 "
        f"{np.corrcoef(res, X[:, 0])[0, 1]:+.2f}、{np.corrcoef(res, X[:, 1])[0, 1]:+.2f}")
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score as ari
    rob = {2: [], 10: []}
    for seed in range(1400, 1440):
        Xs, gs = rings(seed=seed)
        Hs = np.eye(N) - 1.0 / N
        for c in (2, 10):
            zz = np.linalg.eigh(Hs @ np.exp(-sqdist(Xs, Xs) / c) @ Hs)[1][:, -1]
            iv = sorted((zz[gs == q].min(), zz[gs == q].max()) for q in range(3))
            rob[c].append((iv[0][1] < iv[1][0] and iv[1][1] < iv[2][0],
                           ari(gs, KMeans(3, n_init=10, random_state=0).fit_predict(zz[:, None]))))
    for c in (2, 10):
        a = np.array(rob[c])
        say(f"  换 40 批数据（种子 1400–1439），c = {c}：第一主成分在三环上取值互不重叠的 {int(a[:, 0].sum())} 批；"
            f"只用它做 1 维 K 均值的 ARI 中位数 {np.median(a[:, 1]):.2f}（四分位 {np.percentile(a[:, 1], 25):.2f}–{np.percentile(a[:, 1], 75):.2f}），"
            f"≥ 0.9 的 {int((a[:, 1] >= 0.9).sum())} 批")
    for nm, z in zip(("线性 PCA", "核 PCA c = 2", "核 PCA c = 10"), zs):
        rng_ = [f"{z[g == r].min():+.2f}~{z[g == r].max():+.2f}" for r in range(3)]
        gap = all(min(z[g == a].max(), z[g == b].max()) < max(z[g == a].min(), z[g == b].min()) for a, b in ((0, 1), (1, 2), (0, 2)))
        say(f"  {nm}：第一主成分在三个环上的取值范围（内、中、外）" + "，".join(rng_) + f"；三环互不重叠：{gap}")
    fig, AX = plt.subplots(2, 3, figsize=(6.6, 3.3), gridspec_kw={"wspace": 0.12, "hspace": 0.12, "height_ratios": [2.3, 0.75]})
    titles = ["(a) 线性 PCA", "(b) 核 PCA，径向核 c = 2", "(c) 核 PCA，径向核 c = 10"]
    mk = ["o", "s", "^"]
    jit = np.random.default_rng(0).uniform(-0.28, 0.28, N)
    for j, (ax, z) in enumerate(zip(AX[1], zs)):
        lim = np.abs(z).max()
        for r in range(3):
            ax.scatter(z[g == r], r + jit[g == r], s=3, marker=mk[r], c="k", lw=0)
        ax.set_ylim(2.6, -0.6); ax.set_xlim(-1.05 * lim, 1.05 * lim)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["内环", "中环", "外环"] if j == 0 else [])
        ax.set_xticks([]); ax.set_xlabel("第一主成分的取值", fontsize=7.5, labelpad=2)
    axs = AX[0]
    for ax, F, tt, z in zip(axs, fields, titles, zs):
        F = F.reshape(GX.shape)
        lim = np.abs(z).max()
        ax.contourf(GX, GY, F, levels=np.linspace(-lim, lim, 15), cmap="PuOr", extend="both")
        ax.contour(GX, GY, F, levels=np.linspace(-lim, lim, 15), colors="k", linewidths=0.25, alpha=0.5)
        for r in range(3):
            ax.scatter(X[g == r, 0], X[g == r, 1], s=4, marker=mk[r], facecolor="k", edgecolor="w", lw=0.15)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(tt, fontsize=8.5)
    sp.save(fig, OUT / "S18-kpca")
    return fields


# ---------------------------------------------------------------- S18-nmfgeom
def tri(P):
    """三成分比例 (x1, x2, x3) -> 等边三角形里的平面坐标；三个顶点依次是 (0,0)、(1,0)、(1/2, sqrt(3)/2)。"""
    P = np.atleast_2d(P)
    return np.c_[P[:, 1] + P[:, 2] / 2, np.sqrt(3) / 2 * P[:, 2]]


def simplex_nnls(A, b, big=200.0):
    """min ||A^T w - b||，w >= 0 且 sum w = 1（加一行大权重的约束，Cutler 与 Breiman 1994 的做法）。"""
    from scipy.optimize import nnls
    M = np.vstack([A.T, big * np.ones(A.shape[0])])
    return nnls(M, np.r_[b, big])[0]


def archetypes(X, r=3, iters=200, seed=0):
    """原型分析 (14.77)：X ≈ W B X，W、B 每行非负且和为 1。交替：给定原型求 W；最小二乘求原型再投影回数据的凸包。"""
    rng = np.random.default_rng(seed)
    Z = X[rng.choice(len(X), r, replace=False)]
    # 投影回凸包用的是欧氏距离，不保证每步都下降：记下最好的一步，变化很小时才停
    prev, best = np.inf, None
    for it in range(iters):
        W = np.array([simplex_nnls(Z, x) for x in X])
        Zs = np.linalg.lstsq(W, X, rcond=None)[0]
        B = np.array([simplex_nnls(X, z) for z in Zs])
        Z = B @ X
        W = np.array([simplex_nnls(Z, x) for x in X])
        rss = ((X - W @ Z) ** 2).sum()
        if best is None or rss < best[3]:
            best = (Z, W, B, rss)
        if abs(prev - rss) < 1e-12 * max(1.0, rss):
            break
        prev = rss
    return (*best, it + 1)


def nmfgeom():
    from sklearn.cluster import KMeans
    from sklearn.decomposition import NMF
    say("== S18-nmfgeom")
    rng = np.random.default_rng(1461)
    P0 = np.array([[0.72, 0.16, 0.12], [0.12, 0.70, 0.18], [0.16, 0.18, 0.66]])   # 三种“纯”类型的构成比例
    N = 150
    W0 = rng.dirichlet([0.7, 0.7, 0.7], N)
    X = W0 @ P0
    X = X * np.exp(rng.normal(0, 0.03, X.shape))
    X = X / X.sum(1, keepdims=True)                     # 每行是一个样本的三成分构成比例
    say(f"  数据：N = {N}，每行和为 1；各列范围 " + "，".join(f"{X[:, j].min():.2f}–{X[:, j].max():.2f}" for j in range(3)))
    # K 均值
    km = KMeans(3, n_init=20, random_state=0).fit(X)
    # PCA
    xb = X.mean(0)
    _, sv, Vt = np.linalg.svd(X - xb, full_matrices=False)
    say("  PCA：方差占比 " + " ".join(f"{s:.3f}" for s in sv ** 2 / (sv ** 2).sum()) +
        "；前两个方向 " + "；".join("(" + ", ".join(f"{v:+.2f}" for v in Vt[m]) + ")" for m in range(2)))
    # NMF：两个随机起点
    nm = []
    for seed in (3, 11):
        mdl = NMF(3, init="random", random_state=seed, max_iter=20000, tol=1e-10)
        Wn = mdl.fit_transform(X)
        Hn = mdl.components_
        Hs = Hn / Hn.sum(1, keepdims=True)
        err = np.linalg.norm(X - Wn @ Hn) / np.linalg.norm(X)
        nm.append(Hs)
        say(f"  NMF 起点 {seed}：相对重构误差 {err:.1e}；归一化后的三个基 " + "；".join("(" + ", ".join(f"{v:.2f}" for v in h) + ")" for h in Hs))
    Z, Wa, Ba, rss, it = archetypes(X)
    say(f"  原型分析：{it} 步，相对重构误差 {np.sqrt(rss) / np.linalg.norm(X):.1e}；三个原型 " +
        "；".join("(" + ", ".join(f"{v:.2f}" for v in z) + ")" for z in Z) +
        f"；每个原型用到的样本数（B 中权重 > 0.01）{[(b > 0.01).sum() for b in Ba]}")
    # ---- 画图 ----
    fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.15), gridspec_kw={"wspace": 0.12})
    V = tri(np.eye(3))
    T = tri(X)
    for ax, tt in zip(axs, ["(a) K 均值", "(b) PCA", "(c) NMF（两个随机起点）", "(d) 原型分析"]):
        ax.fill(*V.T, color="0.96", zorder=0)
        ax.plot(*np.r_[V, V[:1]].T, color="0.5", lw=0.6)
        for v, s, (dx, dy), ha in zip(V, ["成分 1", "成分 2", "成分 3"], [(0.0, -0.07), (0.0, -0.07), (0, 0.04)], ["left", "right", "center"]):
            ax.text(v[0] + dx, v[1] + dy, s, ha=ha, va="center", fontsize=6.5, color="0.35")
        ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.12, 0.95)
        ax.set_title(tt, fontsize=8.2, pad=1)
    ax = axs[0]
    for c in range(3):
        s = km.labels_ == c
        ax.scatter(*T[s].T, s=4, c=[OK[[0, 4, 2][c]]], lw=0)
    ax.scatter(*tri(km.cluster_centers_).T, s=40, marker="X", c="k", edgecolor="w", lw=0.6, zorder=4)
    ax = axs[1]
    ax.scatter(*T.T, s=4, c="0.55", lw=0)
    m0 = tri(xb)[0]
    for mm, col in zip(range(2), (OK[5], OK[4])):
        d = 3 * sv[mm] / np.sqrt(N) * Vt[mm]
        e = tri(np.vstack([xb - d, xb + d]))
        ax.annotate("", xy=e[1], xytext=e[0], arrowprops=dict(arrowstyle="<->", color=col, lw=1.0))
    ax.scatter(*m0, s=20, c="k", zorder=4)
    ax = axs[2]
    ax.scatter(*T.T, s=4, c="0.55", lw=0)
    for Hs, ls, col in zip(nm, ("-", "--"), (OK[5], OK[4])):
        h = tri(Hs)
        ax.plot(*np.r_[h, h[:1]].T, ls, color=col, lw=1.0)
        ax.scatter(*h.T, s=14, c=col, zorder=4)
    ax = axs[3]
    ax.scatter(*T.T, s=4, c="0.55", lw=0)
    za = tri(Z)
    ax.plot(*np.r_[za, za[:1]].T, color=OK[2], lw=1.0)
    ax.scatter(*za.T, s=30, marker="D", c=OK[2], edgecolor="k", lw=0.4, zorder=4)
    sp.save(fig, OUT / "S18-nmfgeom")


FIGS = {"spectral": spectral, "kpca": kpca, "nmfgeom": nmfgeom, "icarot": icarot}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S18.out"
    old = out.read_text().split("== S18-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S18-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S18-" + s for s in "\n".join(LOG).split("== S18-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
