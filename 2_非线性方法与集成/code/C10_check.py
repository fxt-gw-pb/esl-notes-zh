"""C10（Molnar 7.1、7.5、8.1、8.5、8.6 节配套译读）的数值核对。
运行：taskpolicy -b python3 code/C10_check.py > code/C10_check.out（单核，约 1 分钟）。
  A. xgboost 的 TreeSHAP（pred_contribs，路径依赖版）= 用“树上加权遍历”价值函数暴力枚举 2^p 个联盟得到的 Shapley 值；
     Molnar 8.6.3 节描述的“可到达叶子按样本量加权”是另一种价值函数，结果不同。
  B. 模型完全不用的特征 x2（与 x1 相关）：路径依赖 TreeSHAP 和介入式（边际）Shapley 都给 0，真正的条件期望 Shapley 不给 0。
  C. 线性（logistic）模型、边际价值函数：phi_j = beta_j (x_j - mean x_j)（Molnar 8.5.3 节），且各 phi_j 之和 = f(x) - 平均预测。
  D. Štrumbelj–Kononenko 蒙特卡罗估计（Molnar 8.5.3.3 节）随 M 收敛到精确值。
  E. 偏依赖：sklearn 的树递归算法（ESL 10.13.2 节、习题 10.11 的“从树直接算”）与按式 (10.48) 暴力平均，
     特征独立时只差一个常数，相关时不再只差常数。
数据：SAheart（ESL 第 4 章，公开数据）与模拟数据。
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
SA = HERE.parents[1] / "1_基础与线性方法" / "code" / "data" / "S05_SAheart.csv"


def load_saheart():
    d = pd.read_csv(SA)
    d["famhist"] = (d.famhist == "Present").astype(float)
    X = d.drop(columns="chd").to_numpy(float)
    return X, d.chd.to_numpy(int), list(d.columns[:-1])


# ---------- xgboost 树的解析与两种“缺席特征”价值函数 ----------
def parse_trees(booster):
    trees = []
    for s in booster.get_dump(dump_format="json", with_stats=True):
        nodes = {}

        def walk(n):
            nodes[n["nodeid"]] = n
            for c in n.get("children", []):
                walk(c)
        walk(json.loads(s))
        trees.append(nodes)
    return trees


def fidx(n):
    return int(n["split"][1:]) if n["split"].startswith("f") else None


def ev_path(nodes, x, S, nid=0):
    """Lundberg 等（2018）算法 1：S 里的特征沿 x 的方向走，其余按 cover 比例两边加权。
    cover 在平方损失时是训练样本数；在 binary:logistic 下是二阶导数之和 sum p(1-p)（加权样本量），pred_contribs 也用它。"""
    n = nodes[nid]
    if "leaf" in n:
        return n["leaf"]
    j = n["_j"]
    if j in S:
        return ev_path(nodes, x, S, n["yes"] if x[j] < n["split_condition"] else n["no"])
    a, b = nodes[n["yes"]], nodes[n["no"]]
    return (a["cover"] * ev_path(nodes, x, S, n["yes"]) + b["cover"] * ev_path(nodes, x, S, n["no"])) / n["cover"]


def ev_leafsize(nodes, x, S):
    """Molnar 8.6.3 节的描述：去掉与 x_S 矛盾的叶子，其余叶子按叶内样本量（这里同样用 cover）加权平均。"""
    num = den = 0.0
    stack = [0]
    while stack:
        n = nodes[stack.pop()]
        if "leaf" in n:
            num += n["cover"] * n["leaf"]
            den += n["cover"]
            continue
        j = n["_j"]
        if j in S:
            stack.append(n["yes"] if x[j] < n["split_condition"] else n["no"])
        else:
            stack += [n["yes"], n["no"]]
    return num / den


def prep(trees, names):
    for nodes in trees:
        for n in nodes.values():
            if "split" in n:
                n["_j"] = names.index(n["split"]) if n["split"] in names else fidx(n)
                n["split_condition"] = float(np.float32(n["split_condition"]))  # xgboost 内部用 float32 比较
    return trees


def shapley_bruteforce(v, p):
    """v: frozenset -> 价值。按 Molnar 8.5.3 节的定义式精确求和。"""
    phi = np.zeros(p)
    cache = {}

    def val(S):
        if S not in cache:
            cache[S] = v(S)
        return cache[S]
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for r in range(p):
            w = math.factorial(r) * math.factorial(p - r - 1) / math.factorial(p)
            for S in itertools.combinations(others, r):
                S = frozenset(S)
                phi[j] += w * (val(S | {j}) - val(S))
    return phi, val(frozenset()), val(frozenset(range(p)))


def part_a():
    print("== A. TreeSHAP（xgboost pred_contribs）与两种价值函数的暴力枚举 ==")
    X, y, names = load_saheart()
    m = xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, subsample=1.0, random_state=1,
                          base_score=0.5, n_jobs=1)
    m.fit(X, y)
    bst = m.get_booster()
    trees = prep(parse_trees(bst), [f"f{k}" for k in range(X.shape[1])])
    base = 0.0  # base_score = 0.5 -> margin 0
    contrib = bst.predict(xgb.DMatrix(X[:8]), pred_contribs=True)
    p = X.shape[1]
    d_path, d_leaf = [], []
    for i in range(8):
        x = X[i].astype(np.float32).astype(float)
        ph1, v0, v1 = shapley_bruteforce(lambda S: base + sum(ev_path(t, x, S) for t in trees), p)
        ph2, _, _ = shapley_bruteforce(lambda S: base + sum(ev_leafsize(t, x, S) for t in trees), p)
        d_path.append(np.abs(ph1 - contrib[i, :p]).max())
        d_leaf.append(np.abs(ph2 - contrib[i, :p]).max())
        if i == 0:
            print("  第 1 人：pred_contribs  =", np.round(contrib[0, :p], 4), " bias =", round(float(contrib[0, p]), 4))
            print("           路径加权枚举  =", np.round(ph1, 4), " v(空集) =", round(v0, 4))
            print("           叶子样本量加权 =", np.round(ph2, 4))
            print("  效率性：phi 之和 + bias = %.6f；模型的 margin 预测 = %.6f" % (
                contrib[0].sum(), bst.predict(xgb.DMatrix(X[:1]), output_margin=True)[0]))
    print("  8 人的最大绝对差：路径加权 %.2e；叶子样本量加权 %.3f（logit 尺度）" % (max(d_path), max(d_leaf)))
    print("  特征：", names)


def part_b(rng):
    print("\n== B. 模型不用的相关特征：三种价值函数 ==")
    n, rho = 4000, 0.8
    L = np.linalg.cholesky(np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]]))
    X = rng.standard_normal((n, 3)) @ L.T
    yv = np.where(X[:, 0] > 0, 1.0, -1.0) + 0.5 * X[:, 2] + rng.normal(0, 0.5, n)
    m = xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.1, colsample_bynode=0.5, random_state=1,
                         n_jobs=1, base_score=0.0)
    m.set_params(feature_weights=np.array([1.0, 0.0, 1.0]))
    m.fit(X, yv)
    bst = m.get_booster()
    used = set()
    for s in bst.get_dump():
        used |= {int(t.split("[f")[1].split("<")[0]) for t in s.split("\n") if "[f" in t}
    print("  树里用到的特征下标：", sorted(used), "（x2 = 下标 1 从未用来切分）")
    f = lambda Z: bst.predict(xgb.DMatrix(Z))
    bg = X[rng.choice(n, 400, replace=False)]
    pts = np.array([[1.5, 1.5, 0.0], [-1.0, -1.2, 0.5], [0.3, 1.8, -1.0]])
    tre = bst.predict(xgb.DMatrix(pts), pred_contribs=True)
    Sig = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]])
    Zs = rng.standard_normal((20000, 3))

    def v_cond(x, S):
        S = sorted(S)
        if not S:
            return f(Zs @ np.linalg.cholesky(Sig).T).mean()   # 与非空联盟用同一批总体抽样
        C = [k for k in range(3) if k not in S]
        if not C:
            return f(x[None])[0]
        Sss, Scs = Sig[np.ix_(S, S)], Sig[np.ix_(C, S)]
        mu = Scs @ np.linalg.solve(Sss, x[S])
        Scc = Sig[np.ix_(C, C)] - Scs @ np.linalg.solve(Sss, Scs.T)
        Z = np.tile(x, (len(Zs), 1))
        Z[:, C] = mu + Zs[:, :len(C)] @ np.linalg.cholesky(Scc + 1e-12 * np.eye(len(C))).T
        return f(Z).mean()

    def v_int(x, S):
        Z = bg.copy()
        Z[:, list(S)] = x[list(S)]
        return f(Z).mean()
    print("  点 (x1, x2, x3)        | TreeSHAP phi1 phi2 | 介入式 phi1 phi2 | 条件式 phi1 phi2")
    for k, x in enumerate(pts):
        pi, _, _ = shapley_bruteforce(lambda S: v_int(x, S), 3)
        pc, _, _ = shapley_bruteforce(lambda S: v_cond(x, S), 3)
        print("  (%5.1f, %5.1f, %5.1f)  | %6.3f %6.3f      | %6.3f %6.3f    | %6.3f %6.3f" % (
            *x, tre[k, 0], tre[k, 1], pi[0], pi[1], pc[0], pc[1]))


def part_c():
    print("\n== C. logistic 模型（logit 尺度）：边际价值函数下 phi_j = beta_j (x_j - 均值) ==")
    X, y, names = load_saheart()
    lr = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    f = lambda Z: lr.decision_function(Z)
    worst = 0.0
    for i in range(5):
        x = X[i]

        def v(S):
            Z = X.copy()
            Z[:, list(S)] = x[list(S)]
            return f(Z).mean()
        ph, v0, v1 = shapley_bruteforce(v, X.shape[1])
        worst = max(worst, np.abs(ph - lr.coef_[0] * (x - X.mean(0))).max())
        if i == 0:
            print("  第 1 人 phi =", np.round(ph, 4))
            print("  效率性：sum phi = %.6f，f(x) - 平均 f = %.6f" % (ph.sum(), v1 - v0))
    print("  5 人的 phi 与 beta_j (x_j - 均值) 的最大绝对差：%.1e" % worst)


def part_d(rng):
    print("\n== D. Štrumbelj–Kononenko 蒙特卡罗估计的误差（SAheart xgboost，第 1 人，logit 尺度）==")
    X, y, names = load_saheart()
    m = xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, random_state=1, base_score=0.5, n_jobs=1)
    m.fit(X, y)
    bst = m.get_booster()
    f = lambda Z: bst.predict(xgb.DMatrix(Z), output_margin=True)
    x, p = X[0], X.shape[1]

    def v(S):
        Z = X.copy()
        Z[:, list(S)] = x[list(S)]
        return f(Z).mean()
    exact, _, _ = shapley_bruteforce(v, p)
    j = names.index("age")
    print("  精确（边际价值函数、背景 = 全部 462 人）：phi_age = %.4f" % exact[j])
    rows = []
    for M in (50, 200, 800, 3200):
        est = []
        for rep in range(30):
            Zi = X[rng.integers(0, len(X), M)]
            perm = np.argsort(rng.random((M, p)), axis=1)
            pos = np.argsort(perm, axis=1)[:, j]  # j 在随机顺序里的位置
            before = np.argsort(perm, axis=1) < pos[:, None]  # 排在 j 前面的特征取 x
            xp = np.where(before, x, Zi)
            xm = xp.copy()
            xp[:, j] = x[j]
            xm[:, j] = Zi[:, j]
            est.append((f(xp) - f(xm)).mean())
        rows.append((M, np.mean(est), np.std(est)))
        print("  M = %4d：30 次估计的均值 %.4f，标准差 %.4f" % rows[-1])


def part_e(rng):
    print("\n== E. 偏依赖：树递归算法与式 (10.48) 暴力平均 ==")
    n = 2000
    for rho in (0.0, 0.9):
        Z = rng.standard_normal((n, 2))
        X = np.c_[Z[:, 0], rho * Z[:, 0] + math.sqrt(1 - rho ** 2) * Z[:, 1]]
        yv = X[:, 0] + X[:, 1] + X[:, 0] * X[:, 1] + rng.normal(0, 0.3, n)
        g = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=1).fit(X, yv)
        grid = np.linspace(-1.5, 1.5, 13)
        pb = partial_dependence(g, X, [0], method="brute", grid_resolution=13, custom_values={0: grid})["average"][0]
        pr = partial_dependence(g, X, [0], method="recursion", custom_values={0: grid})["average"][0]
        d = pb - pr
        print("  rho = %.1f：暴力 - 递归 的均值 %.3f（init 常数 %.3f），去掉常数后最大偏离 %.3f；暴力 PD 的变化幅度 %.2f" % (
            rho, d.mean(), g.init_.constant_[0][0], np.abs(d - d.mean()).max(), pb.max() - pb.min()))


if __name__ == "__main__":
    rng = np.random.default_rng(20261205)
    part_a()
    part_b(rng)
    part_c()
    part_d(rng)
    part_e(rng)
