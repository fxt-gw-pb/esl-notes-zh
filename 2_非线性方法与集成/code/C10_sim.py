"""C10 补充图的数据（模拟 + SAheart）。运行：taskpolicy -b python3 code/C10_sim.py > code/C10_sim.out（单核，约 1 分钟）。
输出 code/data/C10_*.csv，作图见 code/supfig_C10.py。
  图 C10-pdp：(a) 正负效应抵消：偏依赖平坦，ICE 分成两束；(b) 特征相关时偏依赖、条件均值与真实偏效应；
              (c) 无交互作用的 logistic 模型（SAheart）：age 的 c-ICE 在概率尺度上呈扇形。
  图 C10-imp：(a) 随机森林：加入相关的“副本”后置换重要性被分摊，去掉重拟合（LOCO）的重要性趋于 0；
              (b) 三种价值函数下的 Shapley 值（模型不用 x2，x2 与 x1 相关）；
              (c) 过拟合模型：测试集上的置换重要性与平均 |SHAP|。
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
SA = HERE.parents[1] / "1_基础与线性方法" / "code" / "data" / "S05_SAheart.csv"
rng = np.random.default_rng(20261205)
XGB = dict(n_jobs=1, random_state=1, base_score=0.0)


def fit(X, y, **kw):
    m = xgb.XGBRegressor(**{**XGB, **kw})
    m.fit(X, y)
    return m


# ---------------- 图 C10-pdp ----------------
def pdp_cancel():
    n = 1000
    x1 = rng.uniform(-1, 1, n)
    x2 = rng.integers(0, 2, n)
    x3 = rng.normal(0, 0.5, n)          # 加一个独立的加性特征，同组的 ICE 曲线才会上下错开成“束”
    y = 2 * x1 * (2 * x2 - 1) + x3 + rng.normal(0, 0.3, n)
    X = np.c_[x1, x2, x3]
    m = fit(X, y, n_estimators=300, max_depth=3, learning_rate=0.05)
    grid = np.linspace(-1, 1, 41)
    rows = []
    ids = np.r_[rng.choice(np.where(x2 == 0)[0], 25, replace=False), rng.choice(np.where(x2 == 1)[0], 25, replace=False)]
    for g in grid:
        Z = X.copy()
        Z[:, 0] = g
        p = m.predict(Z)
        rows.append(dict(id=-1, group=-1, x=g, pred=p.mean()))
        rows += [dict(id=int(i), group=int(x2[i]), x=g, pred=float(p[i])) for i in ids]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "C10_pdp_cancel.csv", index=False)
    pd_ = d[d.id == -1].pred
    print("(a) 抵消：偏依赖的变化幅度 %.3f；两组 ICE 的平均斜率 %.2f 与 %.2f" % (
        pd_.max() - pd_.min(),
        *[np.polyfit(d[d.group == k].x, d[d.group == k].pred, 1)[0] for k in (0, 1)]))


def pdp_corr():
    n, rho = 1000, 0.95
    Z = rng.standard_normal((n, 2))
    X = np.c_[Z[:, 0], rho * Z[:, 0] + math.sqrt(1 - rho ** 2) * Z[:, 1]]
    y = X[:, 0] + X[:, 1] + rng.normal(0, 0.5, n)
    m = fit(X, y, n_estimators=400, max_depth=3, learning_rate=0.05)
    grid = np.linspace(-2.2, 2.2, 23)
    f = m.predict(X)
    rows = []
    for g in grid:
        W = X.copy()
        W[:, 0] = g
        pdv = m.predict(W).mean()
        near = np.abs(X[:, 0] - g) < 0.2
        cond = f[near].mean() if near.sum() >= 10 else np.nan
        # 偏依赖用到的点 (g, x2_i) 有多少落在数据云外：以马氏距离超过 3 计
        Si = np.linalg.inv(np.cov(X.T))
        D = W - X.mean(0)
        far = (np.einsum("ij,jk,ik->i", D, Si, D) > 9).mean()
        rows.append(dict(x=g, pdp=pdv, cond=cond, truth=g + X[:, 1].mean(), far=far))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "C10_pdp_corr.csv", index=False)
    pd.DataFrame(dict(x1=X[:, 0])).to_csv(OUT / "C10_pdp_corr_rug.csv", index=False)
    s = lambda c: np.polyfit(d.x[d[c].notna()], d[c][d[c].notna()], 1)[0]
    print("(b) 相关 rho = %.2f：斜率 偏依赖 %.2f、条件均值 %.2f、真实偏效应 1；x1 = ±2 处偏依赖用到的点在数据云外的比例 %.0f%%、%.0f%%" % (
        rho, s("pdp"), s("cond"), 100 * d.far[np.isclose(d.x, -2)].item(), 100 * d.far[np.isclose(d.x, 2)].item()))


def pdp_link():
    sa = pd.read_csv(SA)
    sa["famhist"] = (sa.famhist == "Present").astype(float)
    X = sa.drop(columns="chd").to_numpy(float)
    y = sa.chd.to_numpy()
    lr = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    j = list(sa.columns).index("age")
    grid = np.arange(15, 65, 1.0)
    eta = []
    for g in grid:
        W = X.copy()
        W[:, j] = g
        eta.append(lr.decision_function(W))
    eta = np.array(eta)               # 网格 × 人
    prob = 1 / (1 + np.exp(-eta))
    c_eta = eta - eta[0]
    c_prob = prob - prob[0]
    base = 1 / (1 + np.exp(-lr.decision_function(X)))   # 每人的实际预测风险
    tert = pd.qcut(base, 3, labels=False)
    rows = [dict(id=i, tert=int(tert[i]), base=base[i], x=g, c_prob=c_prob[k, i], c_eta=c_eta[k, i])
            for i in range(len(X)) for k, g in enumerate(grid)]
    pd.DataFrame(rows).to_csv(OUT / "C10_pdp_link.csv", index=False)
    print("(c) SAheart logistic：age 系数 %.4f；logit 尺度 c-ICE 在 64 岁处的极差 %.1e；概率尺度 c-ICE 在 64 岁处 %.3f–%.3f" % (
        lr.coef_[0, j], np.ptp(c_eta[-1]), c_prob[-1].min(), c_prob[-1].max()))
    for t in range(3):
        print("    预测风险三分位 %d（%.2f–%.2f）：15→64 岁概率增幅中位数 %.3f" % (
            t + 1, base[tert == t].min(), base[tert == t].max(), np.median(c_prob[-1, tert == t])))


# ---------------- 图 C10-imp ----------------
def pfi(m, X, y, cols, R=5):
    e0 = np.mean((y - m.predict(X)) ** 2)
    out = []
    for _ in range(R):
        Z = X.copy()
        perm = rng.permutation(len(X))
        Z[:, cols] = X[perm][:, cols]
        out.append(np.mean((y - m.predict(Z)) ** 2) - e0)
    return np.mean(out)


def imp_split():
    """与 Molnar 7.5.5 节的气温例子一样用随机森林（每次切分随机取 1 个特征，即 mtry = 1）。"""
    rows = []
    rf = lambda X, y: RandomForestRegressor(n_estimators=200, max_features=1, min_samples_leaf=5, n_jobs=1,
                                            random_state=1).fit(X, y)
    for rho in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99):
        for seed in range(3):
            def draw(n):
                Z = rng.standard_normal((n, 3))
                X = np.c_[Z[:, 0], rho * Z[:, 0] + math.sqrt(1 - rho ** 2) * Z[:, 1], Z[:, 2]]
                return X, X[:, 0] + X[:, 2] + rng.normal(0, 0.5, n)
            Xtr, ytr = draw(1000)
            Xte, yte = draw(2000)
            m = rf(Xtr, ytr)
            e0 = np.mean((yte - m.predict(Xte)) ** 2)
            m1 = rf(Xtr[:, 1:], ytr)    # 去掉 x1 重拟合
            loco = np.mean((yte - m1.predict(Xte[:, 1:])) ** 2) - e0
            rows.append(dict(rho=rho, seed=seed, x1=pfi(m, Xte, yte, [0]), x2=pfi(m, Xte, yte, [1]),
                             x12=pfi(m, Xte, yte, [0, 1]), x3=pfi(m, Xte, yte, [2]), loco1=loco))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "C10_imp_split.csv", index=False)
    print("\n(a) 置换重要性（随机森林，测试集 MSE 增量，3 次平均）：")
    print(d.groupby("rho")[["x1", "x2", "x12", "x3", "loco1"]].mean().round(3).to_string())


def shap_valuefn():
    n, rho = 4000, 0.8
    Sig = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]])
    X = rng.standard_normal((n, 3)) @ np.linalg.cholesky(Sig).T
    y = np.where(X[:, 0] > 0, 1.0, -1.0) + 0.5 * X[:, 2] + rng.normal(0, 0.5, n)
    m = xgb.XGBRegressor(**XGB, n_estimators=80, max_depth=2, learning_rate=0.1, colsample_bynode=0.5,
                         feature_weights=np.array([1.0, 0.0, 1.0]))
    m.fit(X, y)
    bst = m.get_booster()
    f = lambda Z: bst.predict(xgb.DMatrix(Z))
    pts = X[rng.choice(n, 150, replace=False)]
    bg = X[rng.choice(n, 300, replace=False)]
    Zs = rng.standard_normal((4000, 3))
    Ef = f(Zs @ np.linalg.cholesky(Sig).T).mean()   # 条件价值函数的空集：与非空联盟用同一批总体抽样

    def v_int(x, S):   # 背景数据统一用 bg（空集也用 bg 的平均，否则 v(空集) 与其他联盟不可比）
        W = bg.copy()
        W[:, S] = x[S]
        return f(W).mean()

    def v_cond(x, S):
        if not S:
            return Ef
        C = [k for k in range(3) if k not in S]
        if not C:
            return f(x[None])[0]
        A = Sig[np.ix_(C, S)] @ np.linalg.inv(Sig[np.ix_(S, S)])
        mu = A @ x[S]
        L = np.linalg.cholesky(Sig[np.ix_(C, C)] - A @ Sig[np.ix_(S, C)] + 1e-12 * np.eye(len(C)))
        W = np.tile(x, (len(Zs), 1))
        W[:, C] = mu + Zs[:, :len(C)] @ L.T
        return f(W).mean()

    def shap3(v, x):
        phi = np.zeros(3)
        for j in range(3):
            o = [k for k in range(3) if k != j]
            for S, w in (([], 1 / 3), ([o[0]], 1 / 6), ([o[1]], 1 / 6), (o, 1 / 3)):
                phi[j] += w * (v(x, sorted(S + [j])) - v(x, S))
        return phi
    tre = bst.predict(xgb.DMatrix(pts), pred_contribs=True)[:, :3]
    rows = []
    for k, x in enumerate(pts):
        for meth, ph in (("TreeSHAP", tre[k]), ("介入式", shap3(v_int, x)), ("条件式", shap3(v_cond, x))):
            rows.append(dict(id=k, method=meth, x1=x[0], x2=x[1], x3=x[2], phi1=ph[0], phi2=ph[1], phi3=ph[2]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "C10_shap_valuefn.csv", index=False)
    print("\n(b) 模型只用 x1、x3（rho(x1, x2) = 0.8），150 个点的平均 |phi|：")
    print(d.groupby("method")[["phi1", "phi2", "phi3"]].apply(lambda t: t.abs().mean()).round(3).to_string())


def overfit():
    p_sig, p_noise, ntr, nte = 2, 10, 200, 3000

    def draw(n):
        X = rng.standard_normal((n, p_sig + p_noise))
        return X, X[:, 0] + X[:, 1] + rng.normal(0, 1, n)
    Xtr, ytr = draw(ntr)
    Xte, yte = draw(nte)
    m = fit(Xtr, ytr, n_estimators=600, max_depth=6, learning_rate=0.1)
    mse_tr = np.mean((ytr - m.predict(Xtr)) ** 2)
    mse_te = np.mean((yte - m.predict(Xte)) ** 2)
    sh_te = np.abs(m.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]).mean(0)
    rows = []
    for j in range(p_sig + p_noise):
        rows.append(dict(feature=f"x{j + 1}", signal=int(j < p_sig), pfi_test=pfi(m, Xte, yte, [j], R=20),
                         pfi_train=pfi(m, Xtr, ytr, [j], R=20), shap_test=sh_te[j]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "C10_overfit.csv", index=False)
    print("\n(c) 过拟合：训练 MSE %.3f，测试 MSE %.3f（噪声方差 1）" % (mse_tr, mse_te))
    print(d.round(3).to_string(index=False))
    nz = d[d.signal == 0]
    print("    噪声特征：测试集置换重要性平均 %.3f，测试集平均 |SHAP| 平均 %.3f（信号特征 %.3f）" % (
        nz.pfi_test.mean(), nz.shap_test.mean(), d[d.signal == 1].shap_test.mean()))


if __name__ == "__main__":
    pdp_cancel()
    pdp_corr()
    pdp_link()
    imp_split()
    shap_valuefn()
    overfit()
