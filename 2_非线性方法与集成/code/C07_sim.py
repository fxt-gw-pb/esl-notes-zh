"""C07 补充图的模拟（单核约 1.5 分钟）。输出 code/data/C07_*.csv，汇总打印到 code/C07_sim.out。
用法：taskpolicy -b python3 -u code/C07_sim.py > code/C07_sim.out

(1) se_median   CASI 10.1–10.2 节：刀切法与自助法标准误，样本均值对样本中位数（偏态数据，n = 25、101）
(2) se_B        CASI 10.2 节与注 †2、†4：学生成绩特征值比的自助法标准误随 B 的蒙特卡罗波动；自助后刀切法
(3) cluster     CASI 10.3 节“多样本自助法”的思路推广：重复测量数据按行重抽与按病人重抽
(4) cover_lnorm CASI 11.2–11.5 节：偏态（对数正态）总体均值的各种 95% 区间，左右两侧的漏覆盖率随 n 的变化
(5) cover_corr  CASI 11.1–11.5 节：二元正态、ρ = 0.5、n = 22 时相关系数的各种区间
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
Z = stats.norm.ppf
PHI = stats.norm.cdf
t0 = time.time()


def jack_se(thj):
    m = len(thj)
    return np.sqrt((m - 1) / m * np.sum((thj - thj.mean()) ** 2))


def qrow(sorted_b, p):
    """每行一个概率 p 的经验分位数（sorted_b 每行已排序）。取最近的次序统计量，不插值；B = 1000 时与 np.quantile 的差别可忽略。"""
    B = sorted_b.shape[1]
    k = np.clip(np.rint(p * (B - 1)).astype(int), 0, B - 1)
    return np.take_along_axis(sorted_b, k[:, None], axis=1)[:, 0]


# ---------------------------------------------------------------- (1) 均值与中位数的标准误
def se_median(R=1000, Bb=200, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for n in (25, 101):
        big = rng.lognormal(0, 0.8, size=(200000, n))
        true = {"均值": big.mean(1).std(), "中位数": np.median(big, 1).std()}
        del big
        for r in range(R):
            x = rng.lognormal(0, 0.8, size=n)
            bx = x[rng.integers(0, n, size=(Bb, n))]
            loo = np.array([np.delete(x, i) for i in range(n)])
            for stat, f in (("均值", np.mean), ("中位数", np.median)):
                rows.append(dict(n=n, stat=stat, method="刀切法", ratio=jack_se(f(loo, axis=1)) / true[stat]))
                rows.append(dict(n=n, stat=stat, method="自助法", ratio=f(bx, axis=1).std(ddof=1) / true[stat]))
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "C07_se_median.csv", index=False)
    s = d.groupby(["n", "stat", "method"]).ratio.describe(percentiles=[0.1, 0.5, 0.9])[["mean", "10%", "50%", "90%"]]
    print("(1) 估计的标准误 / 真实标准差（对数正态 σ = 0.8，各 %d 组数据，自助法 B = %d）：" % (R, Bb))
    print(s.round(2).to_string())
    # 刀切法中位数：删一个点后 θ̂_(i) 只取 2–3 个值（n 奇数时 3 个，n 偶数时 2 个）
    x = np.sort(rng.lognormal(0, 0.8, size=25))
    print("    例：n = 25 时刀切法中位数 θ̂_(i) 的不同取值个数 = %d" % len(np.unique(np.median([np.delete(x, i) for i in range(25)], axis=1))))


# ---------------------------------------------------------------- (2) B 的蒙特卡罗误差
def eigenratio_rows(X, idx):
    out = np.empty(len(idx))
    for b, i in enumerate(idx):
        e = np.linalg.eigvalsh(np.corrcoef(X[i], rowvar=False))
        out[b] = e[-1] / e.sum()
    return out


def se_B(nseed=40):
    X = pd.read_csv(DATA / "C07_student_score.csv").drop(columns="student").to_numpy(float)
    n = len(X)
    rows = []
    for Bv in (25, 50, 100, 200, 500, 1000, 2000):
        for s in range(nseed):
            g = np.random.default_rng(10000 * Bv + s)
            rows.append(dict(B=Bv, seed=s, se=eigenratio_rows(X, g.integers(0, n, size=(Bv, n))).std(ddof=1)))
    d = pd.DataFrame(rows)
    ideal = eigenratio_rows(X, np.random.default_rng(99).integers(0, n, size=(20000, n))).std(ddof=1)
    # 自助后刀切法（CASI 注 †4）：在原来的 2000 个自助样本中，取不含 x_i 的那些算 se_boot(i)；它本身也随种子波动，取 12 组
    jabs, fracs = [], []
    for s in range(12):
        idx = np.random.default_rng(700 + s).integers(0, n, size=(2000, n))
        th = eigenratio_rows(X, idx)
        keep = [~(idx == i).any(1) for i in range(n)]
        jabs.append(jack_se(np.array([th[k].std(ddof=1) for k in keep])))
        fracs.append(np.mean([k.mean() for k in keep]))
    jabs = np.array(jabs)
    jab20 = []   # B = 20000：每个 se_boot(i) 用约 7200 个自助样本
    for s in range(3):
        idx = np.random.default_rng(900 + s).integers(0, n, size=(20000, n))
        th = eigenratio_rows(X, idx)
        jab20.append(jack_se(np.array([th[~(idx == i).any(1)].std(ddof=1) for i in range(n)])))
    # 对照：双层自助法（外层对 22 名学生重抽 150 次，内层 B = 500）给出的 se_boot 自身的标准差
    g = np.random.default_rng(1)
    dbl = np.std([eigenratio_rows(X[ii], g.integers(0, n, size=(500, n))).std(ddof=1)
                  for ii in g.integers(0, n, size=(150, n))], ddof=1)
    d.to_csv(DATA / "C07_se_B.csv", index=False)
    pd.DataFrame(dict(ideal=[ideal], jab=[jabs.mean()], dbl=[dbl])).to_csv(DATA / "C07_se_B_ref.csv", index=False)
    print("(2) 特征值比的 se_boot：B = 20000 时 %.4f；各 B 下 %d 组种子的均值 ± 标准差：" % (ideal, nseed))
    print("    " + "；".join("B = %d：%.4f ± %.4f" % (b, v.se.mean(), v.se.std(ddof=1)) for b, v in d.groupby("B")))
    print("    自助后刀切法（B = 2000，12 组种子）：不含 x_i 的自助样本平均占 %.3f（理论 (1 − 1/22)^22 = %.3f）；se_boot 的刀切法标准误 %.3f ± %.3f（%.3f–%.3f；CASI 注 †4：0.022）"
          % (np.mean(fracs), (1 - 1 / n) ** n, jabs.mean(), jabs.std(ddof=1), jabs.min(), jabs.max()))
    print("    B = 20000 时自助后刀切法（3 组种子）：%s" % ", ".join("%.3f" % v for v in jab20))
    print("    双层自助法给出的 se_boot 自身的标准差：%.3f" % dbl)


# ---------------------------------------------------------------- (3) 重复测量：按行重抽与按病人重抽
def cluster(K=30, m=6, R=1000, Bb=400, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for icc in (0.0, 0.1, 0.3, 0.5, 0.7):
        true_sd = np.sqrt((1 + (m - 1) * icc) / (K * m))
        cov = {"按行重抽": 0, "按病人重抽": 0}
        ratio = {"按行重抽": [], "按病人重抽": []}
        for r in range(R):
            y = np.sqrt(icc) * rng.standard_normal((K, 1)) + np.sqrt(1 - icc) * rng.standard_normal((K, m))
            flat = y.ravel()
            bn = flat[rng.integers(0, K * m, size=(Bb, K * m))].mean(1)
            bc = y.mean(1)[rng.integers(0, K, size=(Bb, K))].mean(1)
            for k, b in (("按行重抽", bn), ("按病人重抽", bc)):
                lo, hi = np.quantile(b, [0.025, 0.975])
                cov[k] += (lo <= 0 <= hi)
                ratio[k].append(b.std(ddof=1) / true_sd)
        for k in cov:
            rows.append(dict(icc=icc, method=k, coverage=cov[k] / R, se_ratio=np.mean(ratio[k])))
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "C07_cluster.csv", index=False)
    print("(3) %d 名病人 × 每人 %d 次测量，总均值的 95%% 百分位数区间（%d 组数据，B = %d）：" % (K, m, R, Bb))
    print(d.round(3).to_string(index=False))


# ---------------------------------------------------------------- (4) 对数正态均值
def cover_lnorm(R=3000, Bb=1000, sigma=1.0, seed=4, batch=60):
    rng = np.random.default_rng(seed)
    theta = np.exp(sigma ** 2 / 2)
    rows = []
    for n in (10, 20, 40, 80, 160):
        miss = {k: [0, 0] for k in ("标准", "百分位数", "BC", "BCa", "自助法 t", "t 区间")}
        for st in range(0, R, batch):
            nb = min(batch, R - st)
            x = rng.lognormal(0, sigma, size=(nb, n))
            xb = x[np.arange(nb)[:, None, None], rng.integers(0, n, size=(nb, Bb, n))]
            mb, sb = xb.mean(2), xb.std(2, ddof=1)
            xm, sx = x.mean(1), x.std(1, ddof=1)
            srt = np.sort(mb, 1)
            se = mb.std(1, ddof=1)
            p0 = np.clip((mb <= xm[:, None]).mean(1), 1 / Bb, 1 - 1 / Bb)
            z0 = Z(p0)
            dev = x - xm[:, None]
            a = (dev ** 3).sum(1) / (6 * ((dev ** 2).sum(1)) ** 1.5)
            tb = np.sort((mb - xm[:, None]) / (sb / np.sqrt(n)), 1)
            lim = {"标准": (xm - 1.96 * se, xm + 1.96 * se),
                   "百分位数": (qrow(srt, np.full(nb, 0.025)), qrow(srt, np.full(nb, 0.975))),
                   "BC": tuple(qrow(srt, PHI(2 * z0 + Z(al))) for al in (0.025, 0.975)),
                   "BCa": tuple(qrow(srt, PHI(z0 + (z0 + Z(al)) / (1 - a * (z0 + Z(al))))) for al in (0.025, 0.975)),
                   "自助法 t": (xm - sx / np.sqrt(n) * qrow(tb, np.full(nb, 0.975)), xm - sx / np.sqrt(n) * qrow(tb, np.full(nb, 0.025))),
                   "t 区间": (xm - stats.t.ppf(0.975, n - 1) * sx / np.sqrt(n), xm + stats.t.ppf(0.975, n - 1) * sx / np.sqrt(n))}
            for k, (lo, hi) in lim.items():
                miss[k][0] += np.sum(lo > theta)   # 区间整体偏高：真值在下限以下
                miss[k][1] += np.sum(hi < theta)   # 区间整体偏低：真值在上限以上
        for k, (ml, mh) in miss.items():
            rows.append(dict(n=n, method=k, miss_low=ml / R, miss_high=mh / R))
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "C07_cover_lnorm.csv", index=False)
    print("(4) 对数正态（σ = %.1f）总体均值的 95%% 区间，%d 组数据、B = %d；miss_low = 真值落在下限以下，miss_high = 真值落在上限以上：" % (sigma, R, Bb))
    print(d.pivot(index="method", columns="n", values=["miss_low", "miss_high"]).round(3).to_string())


# ---------------------------------------------------------------- (5) 相关系数
def corr_rows(x, y):
    xc = x - x.mean(-1, keepdims=True)
    yc = y - y.mean(-1, keepdims=True)
    return (xc * yc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (yc ** 2).sum(-1))


def cover_corr(R=2000, Bb=1000, n=22, rho=0.5, seed=5):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    names = ("标准", "百分位数", "BC", "BCa", "自助法 t", "Fisher z")
    miss = {k: [0, 0] for k in names}
    zs = []
    for r in range(R):
        xy = rng.standard_normal((n, 2)) @ L.T
        x, y = xy[:, 0], xy[:, 1]
        r0 = corr_rows(x, y)
        idx = rng.integers(0, n, size=(Bb, n))
        rb = corr_rows(x[idx], y[idx])
        srt = np.sort(rb)[None, :]
        loo = np.array([corr_rows(np.delete(x, i), np.delete(y, i)) for i in range(n)])
        dv = loo.mean() - loo
        a = (dv ** 3).sum() / (6 * ((dv ** 2).sum()) ** 1.5)
        z0 = Z(np.clip(np.mean(rb <= r0), 1 / Bb, 1 - 1 / Bb))
        zs.append(z0)
        sef = lambda v: (1 - v ** 2) / np.sqrt(n - 3)
        tb = np.sort((rb - r0) / sef(rb))[None, :]
        q = lambda p: qrow(srt, np.atleast_1d(p))[0]
        lim = {"标准": (r0 - 1.96 * rb.std(ddof=1), r0 + 1.96 * rb.std(ddof=1)),
               "百分位数": (q(0.025), q(0.975)),
               "BC": (q(PHI(2 * z0 + Z(0.025))), q(PHI(2 * z0 + Z(0.975)))),
               "BCa": tuple(q(PHI(z0 + (z0 + Z(al)) / (1 - a * (z0 + Z(al))))) for al in (0.025, 0.975)),
               "自助法 t": (r0 - sef(r0) * qrow(tb, np.array([0.975]))[0], r0 - sef(r0) * qrow(tb, np.array([0.025]))[0]),
               "Fisher z": tuple(np.tanh(np.arctanh(r0) + s * 1.96 / np.sqrt(n - 3)) for s in (-1, 1))}
        for k, (lo, hi) in lim.items():
            miss[k][0] += lo > rho
            miss[k][1] += hi < rho
    d = pd.DataFrame([dict(method=k, miss_low=v[0] / R, miss_high=v[1] / R) for k, v in miss.items()])
    d.to_csv(DATA / "C07_cover_corr.csv", index=False)
    print("(5) 二元正态 ρ = %.1f、n = %d 的相关系数，%d 组数据、B = %d（z0 的均值 %.3f）：" % (rho, n, R, Bb, np.mean(zs)))
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    for f in (se_median, se_B, cluster, cover_lnorm, cover_corr):
        f()
        print("    [累计 %.0f 秒]" % (time.time() - t0), flush=True)
