"""S17 复现：ESL 14.3.8 节人类肿瘤微阵列数据（图 14.8、表 14.2）、14.3.10 节国家相异度（表 14.3、图 14.10）、
14.3.12 节层次聚类（图 14.12、14.13），以及 14.3.6 节带 N_k 的准则的反例。
运行：OMP_NUM_THREADS=2 taskpolicy -b python3 code/S17_repro.py > code/S17_repro.out（约 5 分钟）。
数据：code/data/S17_nci.csv（6830 个基因 × 64 个样本，列名为癌症类型）、S17_countries.csv（表 14.3），
均由 ElemStatLearn 包的 nci.RData、countries.RData 导出。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_nci():
    d = pd.read_csv(DATA / "S17_nci.csv")
    X = d.to_numpy().T                                   # 64 个样本 × 6830 个基因（对样本聚类）
    lab = np.array([c.split(".")[0] for c in d.columns])  # 去掉 make.unique 加的后缀
    return X, lab


def part_kmeans(X, lab):
    print("== 图 14.8：K 均值的类内平方和（64 个样本，6830 维）==")
    W = {}
    for K in range(1, 11):
        km = KMeans(n_clusters=K, n_init=200, random_state=0).fit(X)
        W[K] = km.inertia_
    T = ((X - X.mean(0)) ** 2).sum()
    print("  总平方和 T =", round(T))
    print("  " + "  ".join("K=%d:%.0f" % (k, v) for k, v in W.items()))
    print("== 表 14.2：K = 3 时各类的癌症类型 ==")
    km = KMeans(n_clusters=3, n_init=500, random_state=0).fit(X)
    tab = pd.crosstab(km.labels_, lab)
    order = tab.columns
    print(tab.to_string())
    # 不同随机起点的局部极小值
    vals = [KMeans(n_clusters=3, n_init=1, init="random", random_state=s).fit(X).inertia_ for s in range(200)]
    vals = np.round(vals, 0)
    u, c = np.unique(vals, return_counts=True)
    print("  K = 3，200 个随机起点（各跑一次 Lloyd 迭代至收敛）：不同的局部极小值 %d 个；最小 %.0f（出现 %d 次），最大 %.0f" % (
        len(u), u[0], c[0], u[-1]))
    pd.DataFrame(dict(K=list(W), W=list(W.values()))).to_csv(DATA / "S17_nci_W.csv", index=False)
    return order


TYPES = ["BREAST", "CNS", "COLON", "K562", "LEUKEMIA", "MCF7", "MELANOMA", "NSCLC", "OVARIAN", "PROSTATE", "RENAL", "UNKNOWN"]
BOOK_142 = sorted([(3, 5, 0, 0, 0, 0, 1, 7, 6, 2, 9, 1), (2, 0, 0, 2, 6, 2, 7, 2, 0, 0, 0, 0), (2, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0)])


def part_table142(X, lab, nseed=1000):
    """表 14.2 是否在 K 均值的解里出现：随机初始与 k-means++ 各 nseed 个单起点，比较各类癌症类型的计数表。"""
    print("\n== 表 14.2：各起点收敛后的癌症类型计数表（K = 3）==")
    lab = np.array([("K562" if l.startswith("K562") else "MCF7" if l.startswith("MCF7") else l) for l in lab])
    hits, Ws = {}, {}
    for s in range(nseed):
        for init in ("random", "k-means++"):
            km = KMeans(n_clusters=3, n_init=1, init=init, random_state=s).fit(X)
            tab = pd.crosstab(km.labels_, lab).reindex(columns=TYPES, fill_value=0)
            key = tuple(sorted(tuple(int(v) for v in r) for r in tab.to_numpy()))
            hits[key] = hits.get(key, 0) + 1
            Ws[key] = min(Ws.get(key, np.inf), km.inertia_)
    print("  共 %d 个起点，得到 %d 种不同的计数表；原书表 14.2 出现 %d 次" % (2 * nseed, len(hits), hits.get(tuple(BOOK_142), 0)))
    print("  平方和最小的 3 种（列序 %s）：" % " ".join(t[:4] for t in TYPES))
    for k in sorted(hits, key=lambda k: Ws[k])[:3]:
        print("   W = %.0f，出现 %d 次：%s" % (Ws[k], hits[k], k))
    # 与原书计数一致的划分：第 1 类取最好解的第 1 类（计数与原书相同），黑色素瘤 7 例并入第 2 类，
    # 第 1 类以外的 4 个乳腺癌样本 2 个归第 2 类、2 个归第 3 类（共 C(4,2) = 6 种）
    best = KMeans(n_clusters=3, n_init=500, random_state=0).fit(X).labels_
    cA = np.bincount(best[lab == "RENAL"]).argmax()
    A = best == cA
    br = np.where((lab == "BREAST") & ~A)[0]
    print("  与原书表 14.2 计数一致的 6 种划分（第 1 类取最好解的第 1 类）：")
    from itertools import combinations
    for pair in combinations(br, 2):
        C = np.where(A, 0, 1)
        C[(lab == "COLON")] = 2
        C[list(set(br) - set(pair))] = 2
        cent = np.array([X[C == k].mean(0) for k in range(3)])
        D = ((X[:, None, :] - cent[None]) ** 2).sum(2)
        W0 = D[np.arange(len(C)), C].sum()
        lloyd_moves = int((D.argmin(1) != C).sum())
        Nk = np.bincount(C, minlength=3)
        hw = min(Nk[b] / (Nk[b] + 1) * D[i, b] - Nk[C[i]] / (Nk[C[i]] - 1) * D[i, C[i]]
                 for i in range(len(C)) for b in range(3) if b != C[i] and Nk[C[i]] >= 2)
        km = KMeans(n_clusters=3, init=cent, n_init=1).fit(X)
        print("   乳腺癌样本 %s 归第 2 类：W = %.0f；Lloyd 第 2 步要改分 %d 个点；单点改分的最大降幅 %.0f；"
              "由此出发收敛到 W = %.0f" % ([int(v) for v in pair], W0, lloyd_moves, -hw, km.inertia_))


def part_nk():
    print("\n== 14.3.6 节：带 N_k 的准则 (14.33) 不一定被第 2 步降低 ==")
    x = np.array([0, 5, 6, 7, 14.0])
    def crit(C, w):
        return sum((np.sum(C == k) if w else 1) * ((x[C == k] - x[C == k].mean()) ** 2).sum() for k in (0, 1))
    C = np.array([0, 0, 0, 1, 1])
    m = [x[C == k].mean() for k in (0, 1)]
    C2 = np.argmin((x[:, None] - np.array(m)[None]) ** 2, axis=1)
    print("  x = %s，分组 %s，类均值 %s；第 2 步后分组 %s" % (x.tolist(), C.tolist(), np.round(m, 3).tolist(), C2.tolist()))
    print("  按新的类均值：带 N_k %.2f -> %.2f；不带 N_k %.2f -> %.2f" % (crit(C, True), crit(C2, True), crit(C, False), crit(C2, False)))
    old = sum(np.sum(C2 == k) * ((x[C2 == k] - m[k]) ** 2).sum() for k in (0, 1))
    old_u = sum(((x[C2 == k] - m[k]) ** 2).sum() for k in (0, 1))
    print("  仍用旧均值（式 (14.33) 固定 m_k）：带 N_k %.2f -> %.2f；不带 N_k %.2f -> %.2f" % (
        crit(C, True), old, crit(C, False), old_u))


def part_marketing():
    print("\n== 14.2.3 节：人口统计数据（表 14.1）==")
    d = pd.read_csv(DATA / "S17_marketing.csv")
    ordinal = ["Income", "Age", "Edu", "Lived", "Household", "Householdu18"]
    c = d.dropna()
    ncat = sum(int(c[k].nunique()) for k in d.columns if k not in ordinal)
    print("  ElemStatLearn 的 marketing：%d 行 × %d 列；去掉有缺失的行后 %d 行" % (d.shape[0], d.shape[1], len(c)))
    print("  哑变量：%d 个分类变量共 %d 个，%d 个有序变量各按中位数切成 2 个，共 %d 个" % (
        d.shape[1] - len(ordinal), ncat, len(ordinal), ncat + 2 * len(ordinal)))


def part_countries():
    print("\n== 表 14.3 / 图 14.10：国家相异度的 3 中心点聚类（算法 14.2）==")
    D = pd.read_csv(DATA / "S17_countries.csv", index_col=0)
    names = list(D.index)
    M = D.to_numpy()
    n = len(names)
    best = (np.inf, None, None)
    for s in range(300):
        r = np.random.default_rng(s)
        med = list(r.choice(n, 3, replace=False))
        for _ in range(50):
            C = np.argmin(M[:, med], axis=1)
            new = []
            for k in range(3):
                idx = np.where(C == k)[0]
                new.append(idx[np.argmin(M[np.ix_(idx, idx)].sum(1))])
            if sorted(new) == sorted(med):
                break
            med = new
        C = np.argmin(M[:, med], axis=1)
        crit = sum(M[i, med[C[i]]] for i in range(n))
        if crit < best[0] - 1e-9:
            best = (crit, list(med), C.copy())
    crit, med, C = best
    for k in range(3):
        print("  类 %d（中心点 %s）：%s" % (k + 1, names[med[k]], ", ".join(names[i] for i in range(n) if C[i] == k)))
    print("  准则 (14.38) 的值 = %.2f" % crit)
    # EGY 到各类的平均相异度
    e = names.index("EGY")
    for k in range(3):
        idx = [i for i in range(n) if C[i] == k and i != e]
        print("  EGY 到类 %d 的平均相异度 %.2f" % (k + 1, M[e, idx].mean()))


def part_hclust(X, lab):
    print("\n== 图 14.12、14.13：层次聚类（欧氏距离）==")
    d = pdist(X)
    for meth in ("average", "complete", "single"):
        Z = linkage(d, method=meth)
        cc, coph = cophenet(Z, d)
        h = Z[:, 2]
        print("  %-8s 共表型相关系数 %.3f；合并高度 范围 %.1f–%.1f" % (meth, cc, h.min(), h.max()))
        if meth == "average":
            for K in (2, 3, 4):
                cl = fcluster(Z, K, "maxclust")
                sizes = np.bincount(cl)[1:]
                print("    在 K = %d 处切断：各类大小 %s" % (K, sorted(sizes.tolist(), reverse=True)))
            cl = fcluster(Z, 3, "maxclust")
            print(pd.crosstab(cl, lab).to_string())


if __name__ == "__main__":
    X, lab = load_nci()
    print("nci：", X.shape, "；癌症类型", {k: int(v) for k, v in pd.Series(lab).value_counts().items()})
    part_kmeans(X, lab)
    part_marketing()
    part_table142(X, lab)
    part_nk()
    part_countries()
    part_hclust(X, lab)
