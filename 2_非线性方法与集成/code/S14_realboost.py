"""S14 补充：10.9 节式 (10.31)–(10.32) 的实值树桩 boosting，与算法 10.1（叶子只取 ±1）在图 10.2 的数据上比较。

  叶子值取式 (10.32)：gamma_j = 1/2 log(W_j+ / W_j-)，W_j± 为区域内 y = ±1 的观测权重之和；
  切分点按式 (10.31) 选：代入 gamma_j 后，区域 j 的加权指数损失为 2 sqrt(W_j+ W_j-)，取两区域之和最小的切分。
  纯叶子（W_j- = 0）时 gamma_j 为无穷，按 Friedman 等（2000）的做法给 W_j± 各加一个小数 eps。

另外：(b) 10 组重复数据（种子同 S14_boost.py）；(c) 实值树桩拟合出的加性分量 f_j(x_j)；
(d) 权重的有效样本量 ESS/N = (sum w)^2 / (N sum w^2)；(e) 不收缩（learning_rate = 1）时标签噪声下两种损失的比较。

用法：taskpolicy -b python3 -u code/S14_realboost.py > code/S14_realboost.out（约 2 分钟，单核）
数据与 S14_boost.py 第 (1) 部分相同（种子 1014），输出 code/data/S14_realboost.csv、S14_realboost_comp.csv、S14_noise_lr1.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier

from S14_boost import adaboost_m1, make_data

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


class RealStump:
    """两个终端结点的树，叶子值按式 (10.32)，切分按式 (10.31) 的加权指数损失。"""

    def __init__(self, eps):
        self.eps = eps

    def fit(self, X, y, w):
        best = (np.inf, 0, 0.0)
        Wp_all, Wn_all = w[y == 1].sum(), w[y == -1].sum()
        for j in range(X.shape[1]):
            o = np.argsort(X[:, j], kind="mergesort")
            xs, ys, ws = X[o, j], y[o], w[o]
            Lp = np.concatenate([[0.0], np.cumsum(ws * (ys == 1))])     # 左边 y = +1 的权重
            Ln = np.concatenate([[0.0], np.cumsum(ws * (ys == -1))])
            crit = 2 * np.sqrt(Lp * Ln) + 2 * np.sqrt((Wp_all - Lp).clip(0) * (Wn_all - Ln).clip(0))
            ok = np.concatenate([[False], xs[1:] != xs[:-1], [False]])    # 两边都非空、只在取值变化处切
            crit = np.where(ok, crit, np.inf)
            k = int(np.argmin(crit))
            if crit[k] < best[0]:
                best = (crit[k], j, (xs[k - 1] + xs[k]) / 2)
        self.crit, self.j, self.t = best
        right = X[:, self.j] > self.t
        e = self.eps
        self.g = [0.5 * np.log((w[(~right) & (y == 1)].sum() + e) / (w[(~right) & (y == -1)].sum() + e)),
                  0.5 * np.log((w[right & (y == 1)].sum() + e) / (w[right & (y == -1)].sum() + e))]
        return self

    def predict(self, X):
        return np.where(X[:, self.j] > self.t, self.g[1], self.g[0])


def real_boost(X, y, M, Xte, yte, eps, keep=False):
    """式 (10.29) 在指数损失下的向前分步：每步加一棵 RealStump，w_i = exp(-y_i f_{m-1}(x_i))（再归一化）。"""
    n = len(y)
    f, fte = np.zeros(n), np.zeros(len(Xte))
    tr, te, ex, ess, trees = [], [], [], [], []
    for _ in range(M):
        w = np.exp(-y * f)
        w = w / w.sum()
        ess.append(1 / (n * np.sum(w ** 2)))
        g = RealStump(eps).fit(X, y, w)
        f += g.predict(X)
        fte += g.predict(Xte)
        tr.append((np.sign(f) != y).mean())
        te.append((np.sign(fte) != yte).mean())
        ex.append(np.mean(np.exp(-y * f)))
        if keep:
            trees.append((g.j, g.t, g.g[0], g.g[1]))
    return dict(tr=np.array(tr), te=np.array(te), ex=np.array(ex), ess=np.array(ess), trees=trees)


if __name__ == "__main__":
    rng = np.random.default_rng(1014)
    N_TR, N_TE, P, M = 2000, 10000, 10, 400
    X, y = make_data(N_TR, P, rng)
    Xte, yte = make_data(N_TE, P, rng)
    print("(a) 图 10.2 的数据（与 S14_boost.py 相同，种子 1014）：训练 %d、测试 %d" % (N_TR, N_TE))
    rows = dict(m=np.arange(1, M + 1))
    for eps in (0.1 / N_TR, 1.0 / N_TR):
        o = real_boost(X, y, M, Xte, yte, eps, keep=True)
        first0 = int(np.argmax(o["tr"] == 0)) + 1 if (o["tr"] == 0).any() else None
        print("    实值树桩 [式 (10.31)–(10.32)]，eps = %.1e：第 100/200/400 次测试错误率 %.3f / %.3f / %.3f；"
              "训练错误率第 400 次 %.4f，首次为 0：%s；平均指数损失第 250/400 次 %.3f / %.3f"
              % (eps, o["te"][99], o["te"][199], o["te"][-1], o["tr"][-1], first0, o["ex"][249], o["ex"][-1]))
        if eps == 0.1 / N_TR:
            real = o
    rows.update(test_real=real["te"], train_real=real["tr"], exp_real=real["ex"], ess_real=real["ess"])
    res = adaboost_m1(X, y, M, Xte, record_w=range(1, M + 1))
    te_d = np.array([(np.sign(f) != yte).mean() for f in res["Fte"]])
    tr_d = np.array([(np.sign(f) != y).mean() for f in res["F"]])
    ex_d = np.array([np.mean(np.exp(-y * f / 2)) for f in res["F"]])
    ess_d = np.array([np.sum(res["w"][m]) ** 2 / (N_TR * np.sum(res["w"][m] ** 2)) for m in range(1, M + 1)])
    print("    对照 算法 10.1（叶子只取 ±1，加权误分率最小的树桩）：第 100/200/400 次测试错误率 %.3f / %.3f / %.3f；训练第 400 次 %.4f"
          % (te_d[99], te_d[199], te_d[-1], tr_d[-1]))
    print("    权重的有效样本量 ESS/N：算法 10.1 第 10/100/400 次 %.2f / %.2f / %.2f；实值树桩 %.2f / %.2f / %.2f"
          % (ess_d[9], ess_d[99], ess_d[-1], real["ess"][9], real["ess"][99], real["ess"][-1]))
    rows.update(test_discrete=te_d, train_discrete=tr_d, exp_discrete=ex_d, err_discrete=res["err"], ess_discrete=ess_d)
    pd.DataFrame(rows).to_csv(DATA / "S14_realboost.csv", index=False)

    # (b) 10 组重复数据，种子与 S14_boost.py 相同
    reps = []
    for r in range(10):
        rr = np.random.default_rng(2000 + r)
        Xr, yr = make_data(N_TR, P, rr)
        Xs, ys = make_data(N_TE, P, rr)
        o = real_boost(Xr, yr, M, Xs, ys, 0.1 / N_TR)
        reps.append((o["te"][-1], int(np.argmax(o["tr"] == 0)) + 1 if (o["tr"] == 0).any() else np.nan))
    reps = np.array(reps)
    print("(b) 另取 10 组数据，实值树桩第 400 次测试错误率 %.3f ± %.3f（范围 %.3f–%.3f）；训练错误率首次为 0 的迭代 %d–%d"
          % (reps[:, 0].mean(), reps[:, 0].std(ddof=1), reps[:, 0].min(), reps[:, 0].max(), np.nanmin(reps[:, 1]), np.nanmax(reps[:, 1])))

    # (c) 加性分量：把切分变量为 j 的树桩加起来，得 f_j(x_j)；按标准正态下的均值中心化
    xs = np.linspace(-3, 3, 121)
    comp = {"x": xs}
    zq = np.random.default_rng(0).standard_normal(200000)
    for j in range(P):
        fj = lambda x: sum(np.where(x > t, g1, g0) for (jj, t, g0, g1) in real["trees"] if jj == j)  # noqa: E731
        comp["f%d" % (j + 1)] = fj(xs) - np.mean(fj(zq))
    nsplit = np.bincount([t[0] for t in real["trees"]], minlength=P)
    pd.DataFrame(comp).to_csv(DATA / "S14_realboost_comp.csv", index=False)
    cc = np.array([comp["f%d" % (j + 1)] for j in range(P)])
    a = np.polyfit(xs ** 2 - 1, cc.mean(0), 1)
    print("(c) 400 个树桩按切分变量分：%s；10 个分量的平均对 x^2 - 1 回归，斜率 %.3f，残差标准差 %.3f（|x| <= 3）"
          % (list(nsplit), a[0], np.std(cc.mean(0) - np.polyval(a, xs ** 2 - 1))))

    # (e) 不收缩时：标签噪声下两种损失（梯度 boosting，树桩，learning_rate = 1，400 次）
    rows = []
    for noise in (0.0, 0.05, 0.1, 0.2):
        for r in range(3):
            rr = np.random.default_rng(3000 + r)
            Xa, ya = make_data(N_TR, P, rr)
            Xb, yb = make_data(N_TE, P, rr)
            flip = rr.random(N_TR) < noise
            yn = np.where(flip, -ya, ya)
            for loss in ("exponential", "log_loss"):
                gb = GradientBoostingClassifier(loss=loss, max_depth=1, learning_rate=1.0, n_estimators=M,
                                                random_state=0).fit(Xa, yn)
                e = np.array([(p != yb).mean() for p in gb.staged_predict(Xb)])
                rows.append(dict(noise=noise, rep=r, loss=loss, err_min=e.min(), m_best=int(e.argmin()) + 1, err_end=e[-1]))
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "S14_noise_lr1.csv", index=False)
    print("(e) 不收缩（learning_rate = 1、400 次）时标签噪声下两种损失，3 组数据的平均：")
    print(d.groupby(["noise", "loss"])[["err_min", "m_best", "err_end"]].mean().round(3).to_string())
