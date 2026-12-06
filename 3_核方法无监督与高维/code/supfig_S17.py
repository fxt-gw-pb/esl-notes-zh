"""S17（第 14 章 14.1–14.3 节）补充图。运行：taskpolicy -b python3 code/supfig_S17.py [图名 ...]（任意目录均可）。
输出 figures/sup/S17-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S17.out）。
  S17-kmeans   14.3.6、14.3.8 节：nci 数据上 K 均值的局部极小（单个随机起点跑到收敛），约 3 分钟
  S17-gap      14.3.11 节：单峰、强相关的数据里 Gap 统计量的两种参照分布（轴向矩形与主成分矩形），约 3 分钟
  S17-linkage  14.3.12 节：三种连接方式在“两团加一座桥”的模拟数据上的分法，几秒
数据：code/data/S17_nci.csv（由 ElemStatLearn 包的 nci.RData 导出）；其余为模拟数据。
单线程运行（OMP_NUM_THREADS=2 即可），不占满本机。"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
C1, C2, C3, C4 = sp.CATEGORICAL[:4]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load_nci():
    d = pd.read_csv(DATA / "S17_nci.csv")
    return d.to_numpy().T                      # 64 个样本 × 6830 个基因


# ---------------------------------------------------------------- S17-kmeans
def kmeans_fig():
    say("== S17-kmeans")
    X = load_nci()
    # (a) K = 3：单个起点跑到收敛后的平方和
    res = {}
    for init in ("random", "k-means++"):
        res[init] = np.array([KMeans(3, n_init=1, init=init, random_state=s).fit(X).inertia_ for s in range(200)])
    best3 = min(r.min() for r in res.values())
    for init, r in res.items():
        say("  K=3 %-9s 200 个起点：最好 %.0f，达到最好值的比例 %.2f，中位数 %.0f，最差 %.0f" % (
            init, r.min(), np.mean(r < best3 * 1.0001), np.median(r), r.max()))
    # (b) K = 2..8：单个起点停下的平方和比已知最好值高多少
    Ks = list(range(2, 9))
    exc = {init: [] for init in res}
    for K in Ks:
        runs = {init: np.array([KMeans(K, n_init=1, init=init, random_state=1000 + s).fit(X).inertia_
                                for s in range(100)]) for init in res}
        best = min(KMeans(K, n_init=100, random_state=7).fit(X).inertia_, *(r.min() for r in runs.values()))
        for init, r in runs.items():
            exc[init].append(100 * (r / best - 1))
        say("  K=%d 最好 %.0f；100 个单起点达到最好值的比例 random %.2f，k-means++ %.2f；高出的中位数 random %.1f%%，k-means++ %.1f%%" % (
            K, best, np.mean(runs["random"] < best * 1.0001), np.mean(runs["k-means++"] < best * 1.0001),
            np.median(exc["random"][-1]), np.median(exc["k-means++"][-1])))

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    bins = np.linspace(min(r.min() for r in res.values()) - 500, max(r.max() for r in res.values()) + 500, 40)
    a.hist(res["random"] / 1000, bins=bins / 1000, color=C1, alpha=0.75, label="随机选 3 个样本作初始中心")
    a.hist(res["k-means++"] / 1000, bins=bins / 1000, color=C2, alpha=0.6, label="k-means++ 初始化")
    a.axvline(best3 / 1000, color="0.2", lw=0.8, ls="--")
    a.text(best3 / 1000 + 2.2, a.get_ylim()[1] * 0.97, "← 已知最好值 %.0f" % best3, fontsize=6.5, va="top")
    a.set_xlabel("收敛后的类内平方和（千）")
    a.set_ylabel("起点个数")
    a.set_title("(a) $K = 3$，各 200 个单起点", loc="left")
    a.legend(frameon=False, fontsize=6.3, loc="upper right")
    for init, col, mk, dx, nm in (("random", C1, "o", -0.12, "随机初始中心"), ("k-means++", C2, "s", 0.12, "k-means++")):
        q = np.array([np.percentile(e, [10, 50, 90]) for e in exc[init]])
        x = np.array(Ks) + dx
        b.vlines(x, q[:, 0], q[:, 2], color=col, lw=1)
        b.plot(x, q[:, 1], mk, color=col, ms=3.5, label=nm)
    b.set_ylim(bottom=0)
    b.set_xticks(Ks)
    b.set_xlabel("类数 $K$")
    b.set_ylabel("比最好值高出（%）")
    b.set_title("(b) 100 个单起点：中位数与 10%–90% 分位", loc="left")
    b.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S17-kmeans")


# ---------------------------------------------------------------- S17-gap
def _logW(X, Kmax):
    return np.log([KMeans(k, n_init=5, random_state=0).fit(X).inertia_ for k in range(1, Kmax + 1)])


def gap_stat(X, ref, rng, B=20, Kmax=6):
    """Tibshirani 等（2001）的 Gap 统计量；ref='box' 为各变量取值范围的矩形（14.3.11 节），'pca' 为主成分方向上的矩形。"""
    lw = _logW(X, Kmax)
    Xc = X - X.mean(0)
    V = np.linalg.svd(Xc, full_matrices=False)[2] if ref == "pca" else np.eye(X.shape[1])
    Z = Xc @ V.T
    lo, hi = Z.min(0), Z.max(0)
    ref_lw = np.array([_logW(rng.uniform(lo, hi, size=Z.shape) @ V, Kmax) for _ in range(B)])
    G = ref_lw.mean(0) - lw
    s = ref_lw.std(0) * np.sqrt(1 + 1 / B)
    khat = next((k + 1 for k in range(Kmax - 1) if G[k] >= G[k + 1] - s[k + 1]), Kmax)
    return khat, G, s, (lo, hi, V)


def gap_fig():
    say("== S17-gap")
    rng = np.random.default_rng(14)
    rho, N, Kmax = 0.9, 200, 6
    S = [[1, rho], [rho, 1]]
    X = rng.multivariate_normal([0, 0], S, size=N)
    lab = KMeans(3, n_init=20, random_state=0).fit_predict(X)
    out = {ref: gap_stat(X, ref, rng, Kmax=Kmax) for ref in ("box", "pca")}
    for ref, (k, G, s, _) in out.items():
        say("  示例数据 %-3s：估计的类数 %d；Gap = %s" % (ref, k, np.round(G, 3).tolist()))
    # (c) 100 组同分布的数据
    nrep = 100
    cnt = {ref: np.zeros(Kmax + 1, int) for ref in out}
    for r in range(nrep):
        Xr = rng.multivariate_normal([0, 0], S, size=N)
        for ref in cnt:
            cnt[ref][gap_stat(Xr, ref, rng, Kmax=Kmax)[0]] += 1
    for ref, c in cnt.items():
        say("  %d 组数据 %-3s：估计类数 1..6 的次数 %s" % (nrep, ref, c[1:].tolist()))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw=dict(width_ratios=[1, 1.05, 1.05]))
    cols = [C1, C2, C3]
    for k in range(3):
        a.scatter(*X[lab == k].T, s=5, color=cols[k], lw=0)
    lo, hi, _ = out["box"][3]
    box = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) + X.mean(0)   # 参照区域是对中心化数据取的，画图时加回均值
    a.add_patch(Polygon(box, fill=False, ls="--", lw=0.8, ec="0.35"))
    lo, hi, V = out["pca"][3]
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ V + X.mean(0)
    a.add_patch(Polygon(corners, fill=False, ls="-", lw=0.8, ec=C4))
    a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    a.set_title("(a) 单峰数据，$K = 3$ 照样分开", loc="left")
    allp = np.vstack([box, corners])
    span = allp.max(0) - allp.min(0)
    a.set_xlim(allp[:, 0].min() - 0.03 * span[0], allp[:, 0].max() + 0.03 * span[0])
    a.set_ylim(allp[:, 1].min() - 0.03 * span[1], allp[:, 1].max() + 0.03 * span[1])
    a.set_xlabel("虚线：轴向矩形；实线：主成分矩形", fontsize=7)
    ks = np.arange(1, Kmax + 1)
    for ref, col, mk, nm in (("box", "0.35", "o", "轴向矩形"), ("pca", C4, "s", "主成分矩形")):
        k, G, s, _ = out[ref]
        b.errorbar(ks, G, yerr=s, color=col, marker=mk, ms=3.2, lw=1, capsize=2, label="%s（选 $K = %d$）" % (nm, k))
    b.set_xlabel("类数 $K$")
    b.set_ylabel("Gap$(K)$")
    b.set_title("(b) 同一份数据的 Gap 曲线", loc="left")
    b.legend(frameon=False, fontsize=6.2, loc="center right")
    w = 0.38
    b2 = c
    b2.bar(ks - w / 2, cnt["box"][1:], width=w, color="0.55", label="轴向矩形")
    b2.bar(ks + w / 2, cnt["pca"][1:], width=w, color=C4, label="主成分矩形")
    b2.set_xticks(ks)
    b2.set_xlabel("估计的类数")
    b2.set_ylabel("次数（共 %d 组数据）" % nrep)
    b2.set_title("(c) 重复 %d 次" % nrep, loc="left")
    b2.legend(frameon=False, fontsize=6.4, loc="upper right")
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S17-gap")


# ---------------------------------------------------------------- S17-linkage
def linkage_fig():
    say("== S17-linkage")
    rng = np.random.default_rng(3)
    A = rng.normal([-2.2, 0], 0.45, size=(60, 2))
    Bk = rng.normal([2.2, 0], 0.45, size=(60, 2))
    t = np.linspace(-1.3, 1.3, 9)
    bridge = np.c_[t, rng.normal(0, 0.06, t.size)]
    X = np.r_[A, Bk, bridge]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.1), sharey=True)
    for ax, (meth, nm) in zip(axs, (("single", "单连接"), ("complete", "完全连接"), ("average", "组平均"))):
        cl = fcluster(linkage(X, meth), 2, "maxclust")
        sizes = sorted(np.bincount(cl)[1:], reverse=True)
        say("  %-8s 切成 2 类：各类大小 %s" % (meth, [int(v) for v in sizes]))
        big = np.argmax(np.bincount(cl)[1:]) + 1
        ax.scatter(*X[cl == big].T, s=6, color=C1, lw=0)
        ax.scatter(*X[cl != big].T, s=6, color=C2, lw=0)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("%s：两类各 %d、%d 个点" % (nm, *sizes), loc="left", fontsize=7.5)
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "S17-linkage")


FIGS = {"kmeans": kmeans_fig, "gap": gap_fig, "linkage": linkage_fig}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S17.out"           # 按图名替换对应的段落，其余段落保留
    old = out.read_text().split("== S17-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S17-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S17-" + s for s in "\n".join(LOG).split("== S17-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
