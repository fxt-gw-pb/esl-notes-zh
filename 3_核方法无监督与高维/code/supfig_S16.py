"""S16（第 12 章）补充图。运行：python3 code/supfig_S16.py [图名 ...]（任意目录均可）。
输出 figures/sup/S16-*.pdf/.png，数字打印到屏幕（另存 code/supfig_S16.out）。
  S16-svmprob   12.3.2 节末：SVM 的决策值不是概率（一维模拟；Platt 缩放；低发生率与类别权重），本脚本里现算，约 10 秒
  S16-scale     12.3.1 节末：SVM 不是尺度不变的（南非心脏病数据，3 次重复的 5 折交叉验证），约 15 分钟（未标准化时线性 SVM 要上百万步才收敛；有缓存时几秒）
  S16-cgamma    12.3.5 节（图 12.6 后）：混合数据上径向核 SVM 的 (C, gamma) 误差图，约 5 分钟（有缓存时几秒）
数据：code/data/S16_saheart.csv、S16_mixture_{train,grid}.csv，由 code/S16_data.R 从 ElemStatLearn 的 RData 导出。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
C_SVM, C_LR, C_TRUE = "#D55E00", "#0072B2", "0.25"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rbf(a, b, g=1.0):
    return np.exp(-g * (a[:, None] - b[None, :]) ** 2)


def klr(K, y, lam, iters=100):
    """核 logistic 回归：min sum log(1 + exp(-y f)) + lam/2 a'Ka，f = Ka；带惩罚的 IRLS。y 取 ±1。"""
    a = np.zeros(len(y))
    y01 = (y + 1) / 2
    for _ in range(iters):
        f = K @ a
        p = 1 / (1 + np.exp(-f))
        w = np.clip(p * (1 - p), 1e-8, None)
        z = f + (y01 - p) / w
        a_new = np.linalg.solve(w[:, None] * K + lam * np.eye(len(y)), w * z)
        if np.max(np.abs(a_new - a)) < 1e-10:
            return a_new
        a = a_new
    return a


# ---------------------------------------------------------------- S16-svmprob
def svmprob():
    say("== S16-svmprob")
    rng = np.random.default_rng(1201)
    f0 = lambda x: 2.5 * np.sin(1.3 * x) + 0.5 * x                      # 真实的对数比值
    def gen(n):
        x = rng.uniform(-3.5, 3.5, n)     # 比作图范围宽一些，避开边界效应
        return x, np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-f0(x))), 1, -1)
    x, y = gen(400)          # 训练
    xv, yv = gen(400)        # 另一份样本，只用来拟合 Platt 缩放
    lam = 0.1                # 两种方法用同一个核（gamma = 1）和同一个 lambda；SVM 的 C = 1/lambda（式 (12.25)）
    g = np.linspace(-3, 3, 301)
    svm = SVC(kernel="precomputed", C=1 / lam).fit(rbf(x, x), y)
    fs = svm.decision_function(rbf(g, x))
    platt = LogisticRegression(C=1e6).fit(svm.decision_function(rbf(xv, x))[:, None], yv)
    ps = platt.predict_proba(fs[:, None])[:, 1]
    fk = rbf(g, x) @ klr(rbf(x, x), y, lam)
    pk = 1 / (1 + np.exp(-fk))
    p0 = 1 / (1 + np.exp(-f0(g)))
    say(f"  训练 400，支持向量 {len(svm.support_)}；网格上 |f_svm| > 0.8 的比例 {np.mean(np.abs(fs) > 0.8):.2f}，"
        f"f_svm 范围 {fs.min():.2f}–{fs.max():.2f}；真对数比值范围 {f0(g).min():.2f}–{f0(g).max():.2f}，KLR {fk.min():.2f}–{fk.max():.2f}")
    say(f"  按真概率算的误分类率：SVM {np.mean(np.where(fs > 0, 1 - p0, p0)):.3f}，KLR {np.mean(np.where(fk > 0, 1 - p0, p0)):.3f}，"
        f"Bayes {np.mean(np.minimum(p0, 1 - p0)):.3f}")
    say(f"  Platt：p = 1/(1+exp(-({platt.coef_[0, 0]:.2f} f {platt.intercept_[0]:+.2f})))，网格上范围 {ps.min():.3f}–{ps.max():.3f}")
    say(f"  概率的平均绝对误差：Platt {np.mean(np.abs(ps - p0)):.3f}，KLR {np.mean(np.abs(pk - p0)):.3f}")
    for lab, m in (("真概率 > 0.9", p0 > 0.9), ("真概率 < 0.1", p0 < 0.1)):
        say(f"  {lab}（占网格 {m.mean():.2f}）：真 {p0[m].mean():.3f}，Platt {ps[m].mean():.3f}，KLR {pk[m].mean():.3f}")

    # (c) 低发生率：线性 SVM 加类别权重 w，对照 logistic 回归在切点 1/(1 + w) 处
    rng2 = np.random.default_rng(1203)
    def gen2(n):
        X = rng2.normal(size=(n, 2))
        p = 1 / (1 + np.exp(-(-3.7 + 1.2 * X[:, 0] + 0.8 * X[:, 1])))
        return X, np.where(rng2.uniform(size=n) < p, 1, -1), p
    X, Y, _ = gen2(1000)
    Xt, Yt, Pt = gen2(20000)
    say(f"  (c) 发生率：训练 {np.mean(Y == 1):.3f}，测试 {np.mean(Yt == 1):.3f}；真概率 > 0.5 的只占 {np.mean(Pt > 0.5):.4f}")
    lr = LogisticRegression(C=1e6).fit(X, Y)
    plr = lr.predict_proba(Xt)[:, 1]
    sens = lambda pred: np.mean(pred[Yt == 1] == 1)
    spec = lambda pred: np.mean(pred[Yt == -1] == -1)
    ws = np.array([1, 1.5, 2, 3, 4, 6, 9, 14, 19, 29, 39])
    rows = []
    for w in ws:
        cut = 1 / (1 + w)
        ps_ = SVC(kernel="linear", C=1.0, class_weight={1: w, -1: 1}).fit(X, Y).predict(Xt)
        pl_ = np.where(plr > cut, 1, -1)
        po_ = np.where(Pt > cut, 1, -1)
        rows.append((w, cut, sens(ps_), spec(ps_), sens(pl_), spec(pl_), sens(po_), spec(po_), np.mean(ps_ == 1)))
        say(f"    w = {w:4.1f}（切点 {cut:.3f}）：SVM 灵敏度 {rows[-1][2]:.2f}、特异度 {rows[-1][3]:.3f}；"
            f"logistic {rows[-1][4]:.2f}、{rows[-1][5]:.3f}；真概率 {rows[-1][6]:.2f}、{rows[-1][7]:.3f}")
    R = np.array(rows)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    a = ax[0]
    a.plot(g, f0(g), color=C_TRUE, lw=1.0, label="真对数比值")
    a.plot(g, np.sign(f0(g)), color="0.6", lw=0.9, ls=":", label=r"$\mathrm{sign}(p - 1/2)$")
    a.plot(g, fk, color=C_LR, lw=1.2, label="核 logistic 回归")
    a.plot(g, fs, color=C_SVM, lw=1.2, label="SVM")
    a.set_xlabel("$x$"); a.set_ylabel(r"$\hat f(x)$")
    a.set_title("(a) 两种方法估计的函数", loc="left")
    a.legend(frameon=False, fontsize=6.3, loc="upper left")
    b = ax[1]
    b.plot(g, p0, color=C_TRUE, lw=1.0, label="真概率")
    b.plot(g, pk, color=C_LR, lw=1.2, label="核 logistic 回归")
    b.plot(g, ps, color=C_SVM, lw=1.2, label="SVM + Platt 缩放")
    b.set_ylim(0, 1); b.set_xlabel("$x$"); b.set_ylabel(r"$\Pr(Y = 1 \mid x)$")
    b.set_title("(b) 换成概率", loc="left")
    b.legend(frameon=False, fontsize=6.3, loc="lower right")
    c = ax[2]
    c.plot(R[:, 0], R[:, 6], color=C_TRUE, lw=1.0, marker="o", ms=2.5, label=r"真概率 $> 1/(1+w)$")
    c.plot(R[:, 0], R[:, 4], color=C_LR, lw=1.2, ls="--", marker="o", ms=2.5, label=r"logistic，切点 $1/(1+w)$")
    c.plot(R[:, 0], R[:, 2], color=C_SVM, lw=1.2, marker="o", ms=2.5, label="线性 SVM，阳性权重 $w$")
    c.set_xscale("log"); c.set_xticks([1, 2, 4, 9, 19, 39]); c.set_xticklabels(["1", "2", "4", "9", "19", "39"]); c.minorticks_off()
    c.set_ylim(-0.02, 1); c.set_xlabel("阳性类的权重 $w$"); c.set_ylabel("灵敏度")
    c.set_title("(c) 发生率约 5% 时", loc="left")
    c.legend(frameon=False, fontsize=6.3, loc="upper left")
    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "S16-svmprob")



# ---------------------------------------------------------------- S16-scale
SA_COLS = ["sbp", "tobacco", "ldl", "adiposity", "famhist", "typea", "obesity", "alcohol", "age"]
SA_ZH = {"sbp": "收缩压", "tobacco": "累计吸烟量", "ldl": "LDL", "adiposity": "肥胖指数", "famhist": "家族史",
         "typea": "A 型行为", "obesity": "BMI", "alcohol": "饮酒量", "age": "年龄"}


def scale():
    import warnings
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    warnings.simplefilter("ignore")
    say("== S16-scale")
    d = pd.read_csv(DATA / "S16_saheart.csv")
    d["famhist"] = (d.famhist == "Present").astype(float)
    X = d[SA_COLS].to_numpy(float)
    y = d.chd.to_numpy()
    unit = np.ones(len(SA_COLS))
    unit[SA_COLS.index("age")] = 12          # 岁 → 月
    unit[SA_COLS.index("ldl")] = 38.67       # mmol/L → mg/dL
    unit[SA_COLS.index("sbp")] = 1 / 7.5     # mmHg → kPa
    vers = {"标准化": (X - X.mean(0)) / X.std(0), "原书单位": X, "换单位": X * unit}
    for nm, Xv in vers.items():
        v = Xv.var(0)
        top = np.argsort(v)[::-1][:2]
        say(f"  {nm}：方差最大的两个变量 {SA_COLS[top[0]]} {v[top[0]] / v.sum():.2f}、{SA_COLS[top[1]]} {v[top[1]] / v.sum():.2f}")
    # 不嵌套：三种单位共用同样的 3 次重复 × 5 折；每个网格点算 15 折的平均 AUC，取最好的网格点。
    # 这样报告的 AUC 略偏乐观；这里比较的是同一网格下三种单位的差别。标准化版本的均值、标准差只用训练折计算。
    grids = {
        "logistic 回归": [None],
        "线性 SVM": [dict(C=c) for c in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10)],
        "径向核 SVM": [dict(C=c, gamma=g) for c in (0.1, 1, 10, 100, 1e3, 1e4)
                      for g in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1)],
    }
    CAP = int(5e7)                                # 径向核的迭代上限；线性核不设上限（未标准化时 LIBSVM 要上百万步才收敛）
    def make(mn, par):
        if mn == "logistic 回归":
            return LogisticRegression(penalty=None, max_iter=10000)
        if mn == "线性 SVM":
            return SVC(kernel="linear", max_iter=-1, cache_size=500, **par)
        return SVC(kernel="rbf", max_iter=CAP, cache_size=500, **par)
    folds = [(rep, tr, te) for rep in range(3)
             for tr, te in StratifiedKFold(5, shuffle=True, random_state=1600 + rep).split(X, y)]
    cache = DATA / "S16_scale_cv.csv"            # 逐折 AUC 的缓存（约 15 分钟算完）；删掉它就重算
    if cache.exists():
        r = pd.read_csv(cache)
    else:
        rows = []
        for vn, Xv in vers.items():
            for mn, grid in grids.items():
                for gi, par in enumerate(grid):
                    for rep, tr, te in folds:
                        A, B = X[tr] * (unit if vn == "换单位" else 1), X[te] * (unit if vn == "换单位" else 1)
                        if vn == "标准化":                 # 均值和标准差只用训练折
                            mu, sd = A.mean(0), A.std(0); A, B = (A - mu) / sd, (B - mu) / sd
                        m = make(mn, par).fit(A, y[tr])
                        hit = int(mn == "径向核 SVM" and m.n_iter_.max() >= CAP)
                        rows.append((vn, mn, gi, rep, roc_auc_score(y[te], m.decision_function(B)), hit))
        r = pd.DataFrame(rows, columns=["ver", "model", "gi", "rep", "auc", "hit"])
        r.to_csv(cache, index=False)
    best = r.groupby(["ver", "model", "gi"]).auc.mean().reset_index()
    best = best.loc[best.groupby(["ver", "model"]).auc.idxmax()]
    say(f"  撞到迭代上限的拟合：{int(r.hit.sum())} / {len(r)}（只统计径向核）；在各版本最好的参数上：{int(r.merge(best[['ver', 'model', 'gi']]).hit.sum())}")
    rb = r.merge(best[["ver", "model", "gi"]])
    per = rb.groupby(["ver", "model", "rep"]).auc.mean().reset_index()       # 最好网格点上，每次重复的 5 折平均
    summ = per.groupby(["ver", "model"]).auc.agg(["mean", "min", "max"]).reset_index()
    for _, s in summ.iterrows():
        gi = int(best[(best.ver == s.ver) & (best.model == s.model)].gi.iloc[0])
        say(f"  {s.model:<10s} {s.ver:<5s} AUC {s['mean']:.3f}（3 次重复的范围 {s['min']:.3f}–{s['max']:.3f}）；最好的参数 {grids[s.model][gi]}")
    # 径向核：每个单位版本下 AUC 随 gamma 的变化（C 取该 gamma 下最好的）
    rg = r[r.model == "径向核 SVM"].groupby(["ver", "gi"]).auc.mean().reset_index()
    rg["gamma"] = [grids["径向核 SVM"][i]["gamma"] for i in rg.gi]
    for vn in vers:
        s = rg[rg.ver == vn].groupby("gamma").auc.max()
        say(f"  径向核 {vn}：各 gamma 下最好的 AUC " + "，".join(f"{g:g}: {a:.3f}" for g, a in s.items()))
    summ.to_csv(DATA / "S16_scale_auc.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]
    vcol = {"标准化": "#009E73", "原书单位": "#0072B2", "换单位": "#D55E00"}
    for vn, c in vcol.items():
        s = rg[rg.ver == vn].groupby("gamma").auc.max()
        a.plot(np.log10(s.index), s.values, color=c, lw=1.2, marker="o", ms=2.5, label=vn)
    lr_auc = summ[summ.model == "logistic 回归"]["mean"].mean()
    a.axhline(lr_auc, color="0.3", lw=0.8, ls="--")
    a.text(-8, lr_auc + 0.009, "logistic 回归（三种单位相同）", fontsize=6.3, color="0.3", va="bottom")
    a.set_ylim(0.5, 0.8)
    a.set_xlabel(r"径向核的 $\log_{10} \gamma$（每点取最好的 $C$）"); a.set_ylabel("交叉验证 AUC")
    a.set_title("(a) 径向核 SVM：同样的数据，不同的单位", loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="lower left")
    b = ax[1]
    order = SA_COLS
    cols = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "0.55", "0.3"]
    for j, vn in enumerate(["原书单位", "换单位"]):
        v = vers[vn].var(0); v = v / v.sum(); left = 0
        for i, nm in enumerate(order):
            b.barh(j, v[i], left=left, color=cols[i], edgecolor="white", lw=0.4, label=SA_ZH[nm] if j == 0 else None)
            if v[i] > 0.12:
                b.text(left + v[i] / 2, j, SA_ZH[nm], ha="center", va="center", fontsize=6.5, color="white")
            left += v[i]
    b.set_yticks([0, 1]); b.set_yticklabels(["原书单位", "换单位"]); b.invert_yaxis()
    b.set_xlim(0, 1); b.set_xlabel("各变量方差占总方差的比例")
    b.set_title("(b) 谁主导了欧氏距离", loc="left")
    b.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout(w_pad=1.5)
    sp.save(fig, OUT / "S16-scale")



# ---------------------------------------------------------------- S16-cgamma
def cgamma():
    from sklearn.model_selection import StratifiedKFold
    say("== S16-cgamma")
    tr = pd.read_csv(DATA / "S16_mixture_train.csv")
    gd = pd.read_csv(DATA / "S16_mixture_grid.csv")      # ESL 混合数据的 6831 个格点：真概率 prob 与边缘密度 marginal
    X = tr[["x1", "x2"]].to_numpy(); y = np.where(tr.y == 1, 1, -1)
    G = gd[["x1", "x2"]].to_numpy(); p = gd.prob.to_numpy(); w = gd.marginal.to_numpy() / gd.marginal.sum()
    terr = lambda f: np.sum(w * np.where(f > 0, 1 - p, p))     # 精确的测试误差：按真概率和密度加权
    bayes = np.sum(w * np.minimum(p, 1 - p))
    say(f"  训练 {len(y)} 点（坐标未标准化，标准差 {X.std(0).round(2)}）；贝叶斯错误率 {bayes:.4f}")
    from scipy.interpolate import RegularGridInterpolator
    ux, uy = np.unique(G[:, 0]), np.unique(G[:, 1])
    ptr = RegularGridInterpolator((uy, ux), p.reshape(len(uy), len(ux)), bounds_error=False, fill_value=None)(X[:, ::-1]).clip(0, 1)
    say(f"  训练点上：贝叶斯规则（真概率 > 0.5）判错的比例 {np.mean((ptr > 0.5) != (y == 1)):.3f}；"
        f"按这些点处的真概率，期望判错比例 {np.mean(np.minimum(ptr, 1 - ptr)):.3f}（真概率由格点线性插值）")
    lC = np.arange(-2, 4.01, 0.25); lg = np.arange(-2, 1.51, 0.125)
    E = np.zeros((len(lg), len(lC))); SV = E.copy(); CV = E.copy()
    cache = DATA / "S16_cgamma_grid.npz"         # 网格结果的缓存（约 5 分钟算完）；删掉它就重算
    if cache.exists():
        z = np.load(cache); E, SV, CV = z["E"], z["SV"], z["CV"]
    else:
        folds = [(a, b) for r in range(3) for a, b in StratifiedKFold(10, shuffle=True, random_state=1260 + r).split(X, y)]
        for i, g in enumerate(10.0 ** lg):
            for j, C in enumerate(10.0 ** lC):
                m = SVC(C=C, gamma=g).fit(X, y)
                E[i, j] = terr(m.decision_function(G)); SV[i, j] = len(m.support_) / len(y)
                CV[i, j] = np.mean([np.mean(SVC(C=C, gamma=g).fit(X[a], y[a]).predict(X[b]) != y[b]) for a, b in folds])
        np.savez(cache, E=E, SV=SV, CV=CV)
    i0, j0 = np.unravel_index(E.argmin(), E.shape)
    i1, j1 = np.unravel_index(CV.argmin(), CV.shape)
    say(f"  测试误差最小 {E[i0, j0]:.3f}，在 gamma = {10 ** lg[i0]:.3g}、C = {10 ** lC[j0]:.3g}")
    say(f"  10 折交叉验证（3 次重复）选 gamma = {10 ** lg[i1]:.3g}、C = {10 ** lC[j1]:.3g}：CV 误差 {CV[i1, j1]:.3f}，真测试误差 {E[i1, j1]:.3f}")
    say(f"  测试误差 ≤ 0.23 的格点 {np.mean(E <= 0.23):.2f}；这些格点上 log10 C + log10 gamma 的范围 "
        f"{(lC[None, :] + lg[:, None])[E <= 0.23].min():.2f} 到 {(lC[None, :] + lg[:, None])[E <= 0.23].max():.2f}")
    for gv in (5, 1, 0.5, 0.1):                  # 图 12.6 的四个 gamma
        i = np.argmin(np.abs(10 ** lg - gv)); j = E[i].argmin()
        say(f"    gamma = {10 ** lg[i]:.3g}：最好的 C = {10 ** lC[j]:.3g}，测试误差 {E[i, j]:.3f}")
    ig = np.argmin(np.abs(lg - 0))
    say(f"  gamma = 1 这一行：支持点比例 {SV[ig].min():.2f}–{SV[ig].max():.2f}（留一误差的上界），"
        f"测试误差 {E[ig].min():.3f}–{E[ig].max():.3f}，CV 误差 {CV[ig].min():.3f}–{CV[ig].max():.3f}")
    say(f"  全部格点：|CV − 测试误差| 的中位数 {np.median(np.abs(CV - E)):.3f}；支持点比例 − 测试误差 的中位数 {np.median(SV - E):.2f}")
    pts = {"刚好": (0.0, 0.0), "太灵活": (1.0, 3.0), "太僵硬": (-2.0, -1.0)}       # (log10 gamma, log10 C)
    nx, ny = len(np.unique(G[:, 0])), len(np.unique(G[:, 1]))
    gx = G[:, 0].reshape(ny, nx); gy = G[:, 1].reshape(ny, nx)
    assert np.allclose(gx[0], np.unique(G[:, 0]))

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.12, 1, 1]})
    a = ax[0]
    pc = a.pcolormesh(lC, lg, E, cmap="viridis_r", shading="nearest", vmin=bayes, vmax=0.34, rasterized=True)
    a.contour(lC, lg, E, levels=[0.23], colors="white", linewidths=0.8)
    a.plot(lC[j0], lg[i0], marker="*", color="white", ms=8, mec="k", mew=0.4, ls="none")
    a.plot(lC[j1], lg[i1], marker="o", mfc="none", mec="white", ms=7, mew=1.2, ls="none")
    pcol = {"刚好": "k", "太灵活": "#CC79A7", "太僵硬": "#009E73"}
    for k, (gg, cc) in pts.items():
        a.plot(cc, gg, marker="s", ms=4, color=pcol[k], mec="white", mew=0.5, ls="none")
    a.set_xlabel(r"$\log_{10} C$"); a.set_ylabel(r"$\log_{10} \gamma$")
    a.set_title("(a) 测试误差与 $(C, \\gamma)$", loc="left")
    cb = fig.colorbar(pc, ax=a, fraction=0.06, pad=0.03); cb.set_label("测试误差", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    b = ax[1]
    b.scatter(X[y == -1, 0], X[y == -1, 1], s=4, color="#0072B2", alpha=0.45, lw=0)
    b.scatter(X[y == 1, 0], X[y == 1, 1], s=4, color="#E69F00", alpha=0.6, lw=0)
    b.contour(gx, gy, p.reshape(ny, nx), levels=[0.5], colors="0.45", linewidths=1.0, linestyles="--")
    for k, (gg, cc) in pts.items():
        m = SVC(C=10 ** cc, gamma=10 ** gg).fit(X, y); f = m.decision_function(G)
        say(f"  (b) {k}：gamma = {10 ** gg:g}、C = {10 ** cc:g}，测试误差 {terr(f):.3f}，支持点 {len(m.support_)}")
        b.contour(gx, gy, f.reshape(ny, nx), levels=[0], colors=pcol[k], linewidths=1.0)
        b.plot([], [], color=pcol[k], lw=1.0, label=f"{k}（{terr(f):.2f}）")
    b.plot([], [], color="0.45", lw=1.0, ls="--", label=f"贝叶斯（{bayes:.2f}）")
    b.set_xticks([]); b.set_yticks([])
    b.set_title("(b) 三处的决策边界", loc="left")
    b.legend(frameon=False, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, handlelength=1.5,
             columnspacing=1.0, title="括号内为测试误差", title_fontsize=6.0)
    c = ax[2]
    c.plot(lC, E[ig], color="k", lw=1.2, label="真测试误差")
    c.plot(lC, CV[ig], color=C_LR, lw=1.2, ls="--", label="10 折交叉验证")
    c.plot(lC, SV[ig], color=C_SVM, lw=1.2, label="支持点比例")
    c.axhline(bayes, color="0.5", lw=0.7, ls=":")
    c.set_ylim(0, 1); c.set_xlabel(r"$\log_{10} C$"); c.set_ylabel("误差 / 比例")
    c.set_title("(c) $\\gamma = 1$ 时的三种量", loc="left")
    c.legend(frameon=False, fontsize=6.3, loc="upper right")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "S16-cgamma")


FIGS = {"svmprob": svmprob, "scale": scale, "cgamma": cgamma}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for nm in names:
        FIGS[nm]()
    out = HERE / "code" / "supfig_S16.out"           # 按图名替换对应的段落，其余段落保留
    old = out.read_text().split("== S16-") if out.exists() else []
    sec = {s.split("\n", 1)[0].strip(): "== S16-" + s for s in old if s.strip()}
    sec.update({s.split("\n", 1)[0].strip(): "== S16-" + s for s in "\n".join(LOG).split("== S16-") if s.strip()})
    out.write_text("".join(sec[k].rstrip("\n") + "\n" for k in FIGS if k in sec))
