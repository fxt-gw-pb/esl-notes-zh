"""S14（ESL 第 10 章 10.1–10.9）的复现与补充图数据。

  (1) 图 10.2、10.3：自己实现 AdaBoost.M1（算法 10.1），弱分类器为树桩；数据按式 (10.2)
  (2) 二维版本：权重随迭代集中到边界附近的点上（补充图 S14-weights 的数据）
  (3) 10.6 节：训练标签加噪声时，指数损失与二项偏差的测试错误率（同一梯度 boosting 实现，只换损失）
  (4) 10.8 节：spam 数据上 5 结点树的 boosting 与单棵剪枝树、logistic 回归

用法：taskpolicy -b python3 code/S14_boost.py > code/S14_boost.out （约 9 分钟，单核）
输出数据：code/data/S14_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
VOL1 = HERE.parent.parent / "1_基础与线性方法" / "code" / "data"


def make_data(n, p, rng):
    """式 (10.2)：X 为 p 维标准正态，sum X_j^2 > chi2_p(0.5) 时 Y = 1，否则 Y = -1。"""
    X = rng.standard_normal((n, p))
    y = np.where((X ** 2).sum(1) > chi2.ppf(0.5, p), 1, -1)
    return X, y


class Stump:
    """加权误分率最小的树桩：穷举每个变量、每个切分点、两种方向（算法 10.1 第 2(a) 步要的就是它）。
    sklearn 的 DecisionTreeClassifier(max_depth=1) 按 Gini 指数选切分点，不一定使加权误分率最小。"""

    def fit(self, X, y, w):
        best = (np.inf, 0, 0.0, 1)
        for j in range(X.shape[1]):
            o = np.argsort(X[:, j], kind="mergesort")
            xs, ys, ws = X[o, j], y[o], w[o]
            # 预测“x > t 时为 +1、否则为 -1”：错误 = 左边 y=+1 的权重 + 右边 y=-1 的权重
            lp = np.concatenate([[0.0], np.cumsum(ws * (ys == 1))])
            rn = np.concatenate([[0.0], np.cumsum((ws * (ys == -1))[::-1])])[::-1]
            raw = lp + rn                                     # 第 k 个元素：前 k 个点在左边
            ok = np.concatenate([[True], xs[1:] != xs[:-1], [True]])   # 只在取值变化处切
            tot = w.sum()
            for sgn, e in ((1, np.where(ok, raw, np.inf)), (-1, np.where(ok, tot - raw, np.inf))):
                k = int(np.argmin(e))
                if e[k] < best[0]:
                    t = -np.inf if k == 0 else (np.inf if k == len(xs) else (xs[k - 1] + xs[k]) / 2)
                    best = (e[k], j, t, sgn)
        self.err, self.j, self.t, self.sgn = best
        return self

    def predict(self, X):
        return self.sgn * np.where(X[:, self.j] > self.t, 1, -1)


def adaboost_m1(X, y, M, Xte=None, depth=1, record_w=(), weak="stump"):
    """算法 10.1。返回每一步的 alpha、分类器，以及训练/测试的 f_m(x) = sum alpha_m G_m(x)。"""
    n = len(y)
    w = np.full(n, 1.0 / n)                                   # 第 1 步：w_i = 1/N
    F, Fte = np.zeros(n), (np.zeros(len(Xte)) if Xte is not None else None)
    out = dict(alpha=[], err=[], F=[], Fte=[], w={})
    for m in range(1, M + 1):
        if m in record_w:
            out["w"][m] = w.copy()                            # 第 m 个分类器拟合时用的权重
        if weak == "stump":
            g = Stump().fit(X, y, w)                                                         # 2(a)
        else:
            g = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y, sample_weight=w)
        pred = g.predict(X)
        miss = pred != y
        err = np.sum(w * miss) / np.sum(w)                    # 2(b)
        err = np.clip(err, 1e-12, 1 - 1e-12)
        alpha = np.log((1 - err) / err)                       # 2(c)
        w = w * np.exp(alpha * miss)                          # 2(d)
        w = w / w.sum()                                       # 只为数值稳定，不影响结果
        F += alpha * pred
        out["alpha"].append(alpha)
        out["err"].append(err)
        out["F"].append(F.copy())
        if Xte is not None:
            Fte += alpha * g.predict(Xte)
            out["Fte"].append(Fte.copy())
    return out


def main():
    rng = np.random.default_rng(1014)

    # ---- (1) 图 10.2、10.3 ----
    N_TR, N_TE, P, M = 2000, 10000, 10, 400
    X, y = make_data(N_TR, P, rng)
    Xte, yte = make_data(N_TE, P, rng)
    print("(1) 式 (10.2) 的数据：训练 %d、测试 %d，Y = 1 的比例 %.3f / %.3f" % (N_TR, N_TE, (y == 1).mean(), (yte == 1).mean()))
    stump = Stump().fit(X, y, np.full(len(y), 1.0 / len(y)))
    big = DecisionTreeClassifier(max_leaf_nodes=244, random_state=0).fit(X, y)
    e_stump = (stump.predict(Xte) != yte).mean()
    e_big = (big.predict(Xte) != yte).mean()
    print("    单个树桩测试错误率 %.3f（原书 0.458）；244 个终端结点的树 %.3f（原书 0.247）" % (e_stump, e_big))
    res = adaboost_m1(X, y, M, Xte)
    res_gini = adaboost_m1(X, y, M, Xte, weak="gini")
    te_gini = np.array([(np.sign(f) != yte).mean() for f in res_gini["Fte"]])
    print("    用 sklearn 按 Gini 选切分的树桩：第 100/400 次测试错误率 %.3f / %.3f（树桩不是按加权误分率选的）"
          % (te_gini[99], te_gini[-1]))
    te_err = np.array([(np.sign(f) != yte).mean() for f in res["Fte"]])
    tr_err = np.array([(np.sign(f) != y).mean() for f in res["F"]])
    # 图 10.3 的“指数损失”：按 beta_m = alpha_m / 2 的尺度，f(x) = sum beta_m G_m(x)，平均 exp(-y f)
    tr_exp = np.array([np.mean(np.exp(-y * f / 2)) for f in res["F"]])
    print("    AdaBoost 第 %d 次迭代测试错误率 %.3f（原书 0.058）；第 100/200/400 次：%.3f / %.3f / %.3f"
          % (M, te_err[-1], te_err[99], te_err[199], te_err[-1]))
    first0 = int(np.argmax(tr_err == 0)) + 1 if (tr_err == 0).any() else None
    print("    训练错误率第一次为 0 的迭代：%s（原书约 250 次）；此后指数损失继续下降：第 250 次 %.4f，第 400 次 %.4f"
          % (first0, tr_exp[249], tr_exp[-1]))
    print("    加权错误率 err_m：第 1 次 %.3f，第 10 次 %.3f，第 100 次 %.3f，第 400 次 %.3f（都小于 0.5）"
          % (res["err"][0], res["err"][9], res["err"][99], res["err"][-1]))
    # 用 sklearn 的 AdaBoostClassifier（algorithm 默认 SAMME，两类时即 AdaBoost.M1）核对
    from sklearn.ensemble import AdaBoostClassifier
    ab = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=M, learning_rate=1.0, random_state=0).fit(X, y)
    sk_te = np.array([(p != yte).mean() for p in ab.staged_predict(Xte)])
    print("    核对：sklearn AdaBoostClassifier 第 100/400 次测试错误率 %.3f / %.3f；与上面 Gini 树桩版本最大差 %.4f"
          % (sk_te[99], sk_te[-1], np.max(np.abs(sk_te - te_gini[:len(sk_te)]))))
    pd.DataFrame(dict(m=np.arange(1, M + 1), test_err=te_err, test_err_gini=te_gini, train_err=tr_err, train_exp=tr_exp,
                      stump=e_stump, tree244=e_big)).to_csv(DATA / "S14_fig102.csv", index=False)
    # 重复 10 次，看 400 次迭代后测试错误率的波动
    reps = []
    for r in range(10):
        rr = np.random.default_rng(2000 + r)
        Xr, yr = make_data(N_TR, P, rr)
        Xtr_, ytr_ = make_data(N_TE, P, rr)
        o = adaboost_m1(Xr, yr, M, Xtr_)
        reps.append((np.sign(o["Fte"][-1]) != ytr_).mean())
    print("    另取 10 组数据：第 400 次测试错误率 %.3f ± %.3f（范围 %.3f–%.3f）"
          % (np.mean(reps), np.std(reps, ddof=1), min(reps), max(reps)))

    # ---- (2) 二维：权重集中在边界附近 ----
    rng2 = np.random.default_rng(7)
    X2, y2 = make_data(300, 2, rng2)
    o2 = adaboost_m1(X2, y2, 100, record_w=(1, 2, 10, 100))
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-3, 3, 241))
    G = np.column_stack([g1.ravel(), g2.ravel()])
    o2g = adaboost_m1(X2, y2, 100, G)
    rows = []
    for m in (1, 2, 10, 100):
        rows.append(pd.DataFrame(dict(m=m, x1=X2[:, 0], x2=X2[:, 1], y=y2, w=o2["w"][m])))
    pd.concat(rows).to_csv(DATA / "S14_weights_points.csv", index=False)
    grid = pd.DataFrame(dict(x1=G[:, 0], x2=G[:, 1], **{"f%d" % m: o2g["Fte"][m - 1] for m in (1, 10, 100)}))
    grid.to_csv(DATA / "S14_weights_grid.csv", index=False)
    r2 = np.sqrt((X2 ** 2).sum(1))
    rb = np.sqrt(chi2.ppf(0.5, 2))
    for m in (10, 100):
        w = o2["w"][m]
        near = np.abs(r2 - rb) < 0.3
        print("(2) 二维、300 个点：第 %d 个分类器拟合时，离真实边界 0.3 以内的 %d 个点（占 %.0f%%）分到了 %.0f%% 的权重"
              % (m, near.sum(), 100 * near.mean(), 100 * w[near].sum()))

    # ---- (3) 10.6 节：标签噪声下的两种损失 ----
    print("(3) 训练标签随机翻转（测试标签不加噪声），树桩、学习率 0.1、1000 次，取测试错误率最小值与第 1000 次")
    rows = []
    for noise in (0.0, 0.05, 0.1, 0.2):
        for r in range(5):
            rr = np.random.default_rng(3000 + r)
            Xa, ya = make_data(N_TR, P, rr)
            Xb, yb = make_data(N_TE, P, rr)
            flip = rr.random(N_TR) < noise
            yn = np.where(flip, -ya, ya)
            for loss in ("exponential", "log_loss"):
                gb = GradientBoostingClassifier(loss=loss, max_depth=1, learning_rate=0.1, n_estimators=1000,
                                                subsample=1.0, random_state=0).fit(Xa, yn)
                errs = np.array([(p != yb).mean() for p in gb.staged_predict(Xb)])
                # 被翻转的点在最后一步的权重份额（指数损失 exp(-y f)，二项偏差 |负梯度|）
                f = gb.decision_function(Xa)
                if loss == "exponential":
                    wt = np.exp(-yn * f)
                else:
                    wt = 1 / (1 + np.exp(yn * f))
                share = wt[flip].sum() / wt.sum() if flip.any() else np.nan
                rows.append(dict(noise=noise, rep=r, loss=loss, err_min=errs.min(), err_end=errs[-1],
                                 m_best=int(errs.argmin()) + 1, flip_share=share))
    rob = pd.DataFrame(rows)
    rob.to_csv(DATA / "S14_noise.csv", index=False)
    print(rob.groupby(["noise", "loss"])[["err_min", "err_end", "flip_share"]].mean().round(3).to_string())

    # ---- (4) 10.8 节：spam ----
    sp = pd.read_csv(VOL1 / "S04_spam.csv")
    Xs = sp.drop(columns="spam").values
    ys = (sp["spam"] == "spam").values.astype(int)
    perm = np.random.default_rng(2026).permutation(len(ys))
    tr, te = perm[:3065], perm[3065:]
    print("(4) spam：%d 例，%d 个输入，spam 占 %.3f；随机划分训练 %d、测试 %d（原书的划分文件取不到）"
          % (len(ys), Xs.shape[1], ys.mean(), len(tr), len(te)))
    # 5 个终端结点：max_depth 必须设为 None，否则 sklearn 默认 max_depth = 3 会截断深度为 4 的树
    gb = GradientBoostingClassifier(loss="log_loss", max_leaf_nodes=5, max_depth=None, learning_rate=0.1, n_estimators=1000,
                                    random_state=0).fit(Xs[tr], ys[tr])
    errs = np.array([(p != ys[te]).mean() for p in gb.staged_predict(Xs[te])])
    # 迭代次数只用训练集选：训练集内 5 折交叉验证
    cv_m = {}
    for m in (100, 200, 400, 700, 1000):
        g = GradientBoostingClassifier(loss="log_loss", max_leaf_nodes=5, max_depth=None, learning_rate=0.1, n_estimators=m,
                                       random_state=0)
        cv_m[m] = 1 - cross_val_score(g, Xs[tr], ys[tr], cv=5, scoring="accuracy").mean()
    m_cv = min(cv_m, key=cv_m.get)
    se = lambda e: np.sqrt(e * (1 - e) / len(te))  # noqa: E731
    print("    5 结点树的 boosting：训练集 5 折 CV 选 M = %d（CV 错误率 %s）；该 M 的测试错误率 %.3f（标准误 %.3f；原书 0.045）"
          % (m_cv, ", ".join("%d: %.3f" % kv for kv in cv_m.items()), errs[m_cv - 1], se(errs[m_cv - 1])))
    print("    测试错误率随 M：100 %.3f，200 %.3f，400 %.3f，1000 %.3f；最小 %.3f（M = %d，看了测试集，偏乐观）"
          % (errs[99], errs[199], errs[399], errs[-1], errs.min(), errs.argmin() + 1))
    # 单棵树：用代价复杂度剪枝，alpha 由训练集 10 折 CV 选（取 CV 误差最小者，不是原书的一倍标准误规则）
    path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xs[tr], ys[tr])
    alphas = path.ccp_alphas[::max(1, len(path.ccp_alphas) // 40)]
    cvs = [1 - cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), Xs[tr], ys[tr], cv=10).mean() for a in alphas]
    a_best = alphas[int(np.argmin(cvs))]
    tree = DecisionTreeClassifier(ccp_alpha=a_best, random_state=0).fit(Xs[tr], ys[tr])
    e_tree = (tree.predict(Xs[te]) != ys[te]).mean()
    Xl = np.log(Xs + 0.1)                                    # 同第 4 章：输入取 log(x + 0.1)
    lr = LogisticRegression(max_iter=5000, C=1e6).fit(Xl[tr], ys[tr])
    e_lr = (lr.predict(Xl[te]) != ys[te]).mean()
    print("    剪枝 CART：%.3f（%d 个终端结点；原书 0.087）；线性 logistic 回归（log 变换）：%.3f"
          % (e_tree, tree.get_n_leaves(), e_lr))
    pd.DataFrame(dict(m=np.arange(1, 1001), test_err=errs)).to_csv(DATA / "S14_spam_curve.csv", index=False)


if __name__ == "__main__":
    main()
