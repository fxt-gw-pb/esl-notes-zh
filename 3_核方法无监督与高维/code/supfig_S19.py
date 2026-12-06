"""S19（第 14 章 14.8–14.10 节）补充图。运行：python3 code/supfig_S19.py [图名 ...]（任意目录均可）。
输出 figures/sup/S19-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S19.out，按图名替换段落）。
  S19-mds       14.8 节末：国家相异度（表 14.3）上的经典缩放、Sammon 映射、非度量缩放与 Shepard 图，约 5 秒
  S19-manifold  14.9 节末：瑞士卷数据上的 PCA、ISOMAP、LLE；近邻数 k 与噪声让 ISOMAP “短路”，约 1 分钟
  S19-pagerank  14.10 节末：图 14.46 的网络上 PageRank 随阻尼因子 d 的变化、幂法收敛速度，以及“陷阱”网页，约 2 秒
国家数据取自 code/data/S17_countries.csv（ElemStatLearn 包 countries.RData 导出）；其余为模拟数据。"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
OK = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LOG = []
warnings.filterwarnings("ignore", category=FutureWarning)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def pdist_mat(Z):
    return np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))


def align(Z, ref):
    """把构型 Z 用平移、旋转（可含反射）和缩放对齐到 ref（14.5.1 节的 Procrustes），只为便于比较。"""
    A, B = Z - Z.mean(0), ref - ref.mean(0)
    U, s, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    return (A @ R) * (s.sum() / (A ** 2).sum()) + ref.mean(0)


# ---------------------------------------------------------------- S19-mds
def classical_mds(D, k=2):
    N = len(D)
    H = np.eye(N) - np.ones((N, N)) / N
    B = -0.5 * H @ (D ** 2) @ H
    lam, E = np.linalg.eigh(B)
    lam, E = lam[::-1], E[:, ::-1]
    return E[:, :k] * np.sqrt(lam[:k]), lam


def place_labels(fig, ax, Z, labels, fs=6.5):
    """贪心放标签：在一圈候选位置里挑不与已放标签、数据点重叠的；离得远时画引线。"""
    px = fig.dpi / 72
    P = ax.transData.transform(Z)
    boxes = []
    cand = [(dx, dy) for r in (3, 9, 16, 24) for dx, dy in
            ((r, r * 0.3), (r, -r - 6), (-1, r), (-1, -r - 7), (r, -3), (-1, -3))]
    for i, lab in enumerate(labels):
        w, h = len(lab) * fs * px * 1.02, fs * px * 1.15
        best = None
        for dx, dy in cand:
            x0 = P[i, 0] + (dx * px if dx >= 0 else -w - 3 * px)
            y0 = P[i, 1] + dy * px
            bb = (x0, y0, x0 + w, y0 + h)
            ov = sum(max(0, min(bb[2], b[2]) - max(bb[0], b[0])) * max(0, min(bb[3], b[3]) - max(bb[1], b[1]))
                     for b in boxes)
            ov += sum(1e3 for q in P if bb[0] - 2 < q[0] < bb[2] + 2 and bb[1] - 2 < q[1] < bb[3] + 2)
            if best is None or ov < best[0] - 1e-9:
                best = (ov, bb, dx, dy)
            if ov == 0:
                break
        _, bb, dx, dy = best
        boxes.append(bb)
        off = ((bb[0] - P[i, 0]) / px, (bb[1] - P[i, 1]) / px)
        far = abs(dy) > 10 or (dx > 10)
        ax.annotate(lab, Z[i], xytext=off, textcoords="offset points", fontsize=fs, ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-", color="0.55", lw=0.4, shrinkA=0, shrinkB=2) if far else None)


def sammon(D, Z0, iters=3000):
    from scipy.optimize import minimize
    iu = np.triu_indices(len(D), 1)
    d = D[iu]

    def f(z):
        Z = z.reshape(-1, 2)
        diff = Z[:, None, :] - Z[None, :, :]
        E = np.sqrt((diff ** 2).sum(-1)) + 1e-12
        e = E[iu]
        val = ((d - e) ** 2 / d).sum() / d.sum()
        G = np.zeros_like(E)
        G[iu] = -2 * (d - e) / d / e / d.sum()
        G = G + G.T
        grad = (G[:, :, None] * diff).sum(1)
        return val, grad.ravel()

    r = minimize(f, Z0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": iters})
    return r.x.reshape(-1, 2), r.fun


def mds():
    import pandas as pd
    from sklearn.isotonic import IsotonicRegression
    from sklearn.manifold import MDS
    say("== S19-mds")
    Df = pd.read_csv(DATA / "S17_countries.csv", index_col=0)
    names = list(Df.index)
    zh = {"BEL": "比利时", "BRA": "巴西", "CHI": "中国", "CUB": "古巴", "EGY": "埃及", "FRA": "法国", "IND": "印度",
          "ISR": "以色列", "USA": "美国", "USS": "苏联", "YUG": "南斯拉夫", "ZAI": "扎伊尔"}
    D = Df.values.astype(float)
    N = len(D)
    iu = np.triu_indices(N, 1)
    # K 中心点（K = 3）穷举，对照图 14.10
    best = min(combinations(range(N), 3), key=lambda m: D[:, m].min(1).sum())
    cl = D[:, best].argmin(1)
    say("K 中心点（K=3）中心：", [names[m] for m in best], " 准则 (14.38) =", round(D[:, best].min(1).sum(), 2))
    for k in range(3):
        say("  类", k + 1, ":", " ".join(names[i] for i in range(N) if cl[i] == k))
    Zc, lam = classical_mds(D)
    say("经典缩放：-1/2 H D^2 H 的特征值", np.round(lam, 2).tolist())
    say("  负特征值个数", int((lam < -1e-8).sum()), "，负特征值绝对值之和 / 正特征值之和 =",
        round(-lam[lam < 0].sum() / lam[lam > 0].sum(), 3),
        "；前两个占正特征值之和", round(lam[:2].sum() / lam[lam > 0].sum(), 3))
    Zs, sv = sammon(D, Zc)
    say("Sammon 映射：应力 (14.99 归一化) =", round(sv, 4))
    best_nm = None
    for seed in range(20):
        m = MDS(n_components=2, metric=False, dissimilarity="precomputed", random_state=seed, n_init=1,
                max_iter=3000, eps=1e-9, normalized_stress="auto")
        Zn = m.fit_transform(D)
        if best_nm is None or m.stress_ < best_nm[1]:
            best_nm = (Zn, m.stress_)
    Zn, sn = best_nm
    say("非度量缩放（sklearn SMACOF，20 个随机起点取最好）：Kruskal stress-1 =", round(sn, 4))
    Zs, Zn = align(Zs, Zc), align(Zn, Zc)
    res = {}
    for lab, Z in (("经典", Zc), ("Sammon", Zs), ("非度量", Zn)):
        e = pdist_mat(Z)[iu]
        from scipy.stats import pearsonr, spearmanr
        res[lab] = e
        say(f"  {lab}：二维距离与原相异度的 Pearson r = {pearsonr(e, D[iu])[0]:.3f}，Spearman = {spearmanr(e, D[iu])[0]:.3f}")
    # 最差的一对（经典缩放）：按最小二乘比例缩放后残差最大
    e = res["经典"]
    b = (e @ D[iu]) / (D[iu] @ D[iu])
    j = np.argmax(np.abs(e - b * D[iu]))
    say("  经典缩放偏离最大的一对：", names[iu[0][j]], names[iu[1][j]], "相异度", D[iu][j], "二维距离", round(e[j], 2))
    # 小相异度对的保持：最小的 15 对的相对误差（按各自最小二乘比例）
    small = np.argsort(D[iu])[:15]
    for lab in ("经典", "Sammon"):
        e = res[lab]
        bb = (e @ D[iu]) / (D[iu] @ D[iu])
        say(f"  {lab}：相异度最小的 15 对，|二维距离/比例 - 相异度|/相异度 的均值 =",
            round(np.mean(np.abs(e[small] / bb - D[iu][small]) / D[iu][small]), 3))

    fig = plt.figure(figsize=(7.2, 4.45))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.95], hspace=0.3)
    top, bot = gs[0].subgridspec(1, 3, wspace=0.08), gs[1].subgridspec(1, 3, wspace=0.5)
    axs = [fig.add_subplot(top[0, j]) for j in range(3)]
    cols = [OK[4], OK[5], OK[2]]
    lo, hi = Zc.min(0), Zc.max(0)
    pad = 0.18 * (hi - lo)
    for ax, (Z, tt) in zip(axs, ((Zc, "(a) 经典缩放"), (Zs, "(b) Sammon 映射"), (Zn, "(c) 非度量缩放"))):
        ax.scatter(*Z.T, s=18, c=[cols[c] for c in cl], zorder=3)
        ax.set_title(tt, fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_aspect("equal", "box")
    ax = fig.add_subplot(bot[0, 0])
    kk = np.arange(1, N + 1)
    ax.bar(kk, lam, color=[OK[4] if v > 0 else OK[5] for v in lam], width=0.7)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(kk)
    ax.set_xlabel("特征值序号")
    ax.set_ylabel("特征值")
    ax.set_title("(d) 双重中心化矩阵的特征值", fontsize=8.5)
    ax = fig.add_subplot(bot[0, 1:])
    for lab, col, mk in (("经典", OK[4], "o"), ("Sammon", OK[5], "^"), ("非度量", OK[2], "s")):
        e = res[lab]
        ax.scatter(D[iu], e / np.median(e) * np.median(D[iu]), s=9, color=col, marker=mk, lw=0, alpha=0.8, label=lab)
    o = np.argsort(D[iu])
    iso = IsotonicRegression().fit(D[iu], res["非度量"] / np.median(res["非度量"]) * np.median(D[iu]))
    ax.step(D[iu][o], iso.predict(D[iu][o]), where="post", color=OK[2], lw=0.9, label="非度量：单调回归")
    lim = [D[iu].min() * 0.8, D[iu].max() * 1.05]
    ax.plot(lim, lim, ls="--", color="0.5", lw=0.7)
    ax.set_xlabel("原相异度 $d_{ii'}$")
    ax.set_ylabel("二维距离（缩放到同一中位数）")
    ax.set_title("(e) Shepard 图：66 对国家", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", handletextpad=0.2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.09)
    fig.canvas.draw()
    for ax, Z in zip(axs, (Zc, Zs, Zn)):
        place_labels(fig, ax, Z, [zh[n] for n in names])
    sp.save(fig, OUT / "S19-mds")


# ---------------------------------------------------------------- S19-manifold
def manifold():
    from scipy.stats import spearmanr
    from sklearn.datasets import make_swiss_roll
    from sklearn.decomposition import PCA
    from sklearn.manifold import Isomap, LocallyLinearEmbedding
    from sklearn.neighbors import NearestNeighbors
    say("== S19-manifold")
    N = 1000
    X, t = make_swiss_roll(N, noise=0.0, random_state=0)

    def rho(Z):
        return max(abs(spearmanr(Z[:, j], t)[0]) for j in range(Z.shape[1]))

    def shortcuts(X, k):
        """k 近邻图（无向，互为近邻只算一条）里“跨层”的边：两端的卷上位置参数 t 相差超过 pi（相邻两层差 2 pi）。"""
        _, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
        E = {(min(i, j), max(i, j)) for i in range(len(X)) for j in idx[i, 1:]}
        return sum(abs(t[i] - t[j]) > np.pi for i, j in E), len(E)

    emb = {}
    emb["pca"] = PCA(2).fit_transform(X)
    for k in (10, 30):
        emb[f"iso{k}"] = Isomap(n_neighbors=k, n_components=2).fit_transform(X)
    emb["lle"] = LocallyLinearEmbedding(n_neighbors=12, n_components=2, random_state=0).fit_transform(X)
    for nm, Z in emb.items():
        say(f"  {nm}：坐标与卷上位置 t 的最大 |Spearman| = {rho(Z):.3f}")
    for k in (10, 30):
        c, m = shortcuts(X, k)
        say(f"  k = {k}：k 近邻图（无向）共 {m} 条边，其中跨层 {int(c)} 条")
    ks = [5, 8, 10, 12, 15, 18, 20, 25, 30]
    curves = {}
    for sd in (0.0, 0.5, 1.0):
        Xn, tn = make_swiss_roll(N, noise=sd, random_state=0)
        r = []
        for k in ks:
            Z = Isomap(n_neighbors=k, n_components=2).fit_transform(Xn)
            r.append(max(abs(spearmanr(Z[:, j], tn)[0]) for j in range(2)))
        curves[sd] = r
        say(f"  噪声 sd={sd}：ISOMAP 在 k =", ks, "的 |Spearman| =", np.round(r, 3).tolist())

    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.34)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=2, lw=0)
    ax.set_title("(a) 瑞士卷（颜色 = 卷上位置）", fontsize=8.5)
    ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
    ax.view_init(12, -72)
    panels = [("pca", "(b) 主成分（= 经典缩放）"), ("iso10", "(c) ISOMAP，k = 10"),
              ("iso30", "(d) ISOMAP，k = 30：短路"), ("lle", "(e) LLE，K = 12")]
    pos = [gs[0, 1], gs[0, 2], gs[1, 0], gs[1, 1]]
    for (nm, tt), g in zip(panels, pos):
        ax = fig.add_subplot(g)
        Z = emb[nm]
        ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap="viridis", s=2, lw=0)
        ax.set_title(tt, fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
    ax = fig.add_subplot(gs[1, 2])
    for (sd, r), col in zip(curves.items(), (OK[4], OK[0], OK[5])):
        ax.plot(ks, r, "o-", ms=3, color=col, lw=1, label=f"{sd:g}")
    ax.set_xlabel("近邻数 k")
    ax.set_ylabel("|Spearman 相关|")
    ax.set_ylim(0, 1.05)
    ax.set_title("(f) ISOMAP：k 与噪声", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.52), title="噪声 sd",
              title_fontsize=6.5, handlelength=1.2)
    sp.save(fig, OUT / "S19-manifold")


# ---------------------------------------------------------------- S19-pagerank
def pagerank_power(L, d, iters=200, tol=0.0):
    N = L.shape[0]
    c = L.sum(0)
    A = (1 - d) * np.ones((N, N)) / N + d * L / c
    p = np.ones(N) / N
    hist = [p]
    for _ in range(iters):
        p = A @ p
        hist.append(p)
    return p, np.array(hist), A


def pagerank():
    say("== S19-pagerank")
    L = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1], [0, 0, 0, 0]], float)  # 式 (14.111)
    p, _, A = pagerank_power(L, 0.85, 500)
    say("图 14.46，d = 0.85：p * N =", np.round(4 * p, 4).tolist(), "（原书 1.49, 0.78, 1.58, 0.15）")
    ds = np.linspace(0, 0.99, 100)
    P = np.array([pagerank_power(L, d, 2000)[0] for d in ds])
    for d in (0.5, 0.85, 0.99):
        pp, _, A = pagerank_power(L, d, 3000)
        ev = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
        say(f"  d = {d}：p*N = {np.round(4 * pp, 3).tolist()}，A 的特征值模 {np.round(ev, 3).tolist()}")
    # 收敛：误差 ||p_k - p||_1，参照 d^k
    errs = {}
    for d in (0.5, 0.85, 0.99):
        pinf = pagerank_power(L, d, 5000)[0]
        _, h, _ = pagerank_power(L, d, 60)
        errs[d] = np.abs(h - pinf).sum(1)
        say(f"  d = {d}：初始 L1 误差 {errs[d][0]:.3f}，上界 {errs[d][0]:.3f} * d^k 是否处处成立：", bool((errs[d] <= errs[d][0] * d ** np.arange(61) + 1e-15).all()))
        k = np.argmax(errs[d] < 1e-6) if (errs[d] < 1e-6).any() else None
        say(f"  d = {d}：幂法从均匀分布出发，L1 误差降到 1e-6 需 {k} 步" if k else
            f"  d = {d}：60 步后 L1 误差 {errs[d][-1]:.2e}")
    # 带“陷阱”的合成网络：1->2,3; 2->1; 3->1,4; 4<->5（4、5 只互链）
    T = np.zeros((5, 5))
    for j, i in ((0, 1), (0, 2), (1, 0), (2, 0), (2, 3), (3, 4), (4, 3)):
        T[i, j] = 1
    PT = np.array([pagerank_power(T, d, 3000)[0] for d in ds])
    for d in (0.5, 0.85, 0.99):
        pp = pagerank_power(T, d, 5000)[0]
        say(f"  陷阱网络 d = {d}：各页 PageRank（和为 1）{np.round(pp, 3).tolist()}，网页 4、5 合计 {pp[3:].sum():.3f}")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axs[0]
    for i, col in enumerate((OK[4], OK[0], OK[2], OK[5])):
        ax.plot(ds, 4 * P[:, i], color=col, lw=1.2, label=f"网页 {i + 1}")
    ax.axvline(0.85, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("阻尼因子 d")
    ax.set_ylabel("PageRank（和为 N = 4）")
    ax.set_title("(a) 图 14.46 的网络", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.2)
    ax = axs[1]
    kk = np.arange(61)
    for (d, e), col in zip(errs.items(), (OK[4], OK[0], OK[5])):
        ax.semilogy(kk, np.maximum(e, 1e-17), color=col, lw=1.2, label=f"d = {d}")
        ax.semilogy(kk, e[0] * d ** kk, color=col, lw=0.7, ls="--")
    ax.set_ylim(1e-15, 4)
    ax.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.set_yticklabels(["1e-15", "1e-12", "1e-9", "1e-6", "0.001", "1"])
    ax.minorticks_off()
    ax.set_xlabel("幂法迭代次数")
    ax.set_ylabel("与极限之差（L1）")
    ax.set_title("(b) 幂法收敛；虚线为上界", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax = axs[2]
    ax.stackplot(ds, PT[:, :3].sum(1), PT[:, 3:].sum(1), colors=[OK[1], OK[6]], alpha=0.85,
                 labels=["网页 1–3", "网页 4、5（陷阱）"])
    ax.set_xlabel("阻尼因子 d")
    ax.set_ylabel("PageRank 份额")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 0.99)
    ax.set_title("(c) 只进不出的“陷阱”", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "S19-pagerank")


FIGS = {"mds": mds, "manifold": manifold, "pagerank": pagerank}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S19.out"
    old = out.read_text().split("== S19-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S19-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S19-" + s for s in "\n".join(LOG).split("== S19-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
