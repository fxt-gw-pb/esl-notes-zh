"""S14（第 10 章 10.1–10.9）补充图。运行：taskpolicy -b python3 code/supfig_S14.py > code/supfig_S14.out（约 1 分钟）。
先运行 code/S14_boost.py 与 code/S14_realboost.py 生成 code/data/S14_*.csv。输出 figures/sup/S14-*.pdf/.png。
  S14-fig102  10.4 节：图 10.2、10.3 的复现——算法 10.1（叶子 ±1）与式 (10.32) 的实值树桩；实值树桩模型的加性分量
  S14-weights 10.4 节：二维例子上权重集中到边界附近；10 维例子上 err_m 与权重的有效样本量
  S14-losses  10.5–10.6 节：同一刻度下的分类损失（含原书图 10.4 实际画出的曲线）、各损失给观测的“权重”、
              总体极小点 f*(p)、回归损失的 psi 函数
  S14-noise   10.6 节：训练标签随机翻转时指数损失与二项偏差（同一梯度 boosting，只换损失）
  S14-calib   10.5 节与延伸框：把 boosting 的得分换成概率——校准曲线、因子 2 的陷阱、校准斜率随迭代次数
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "code"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import chi2  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from S14_boost import adaboost_m1, make_data  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
warnings.filterwarnings("ignore")
B, V, G, O, P, S = sp.CATEGORICAL   # 蓝、朱红、绿、橙、紫、天蓝
DISC, REAL = B, V                   # 算法 10.1 用蓝，实值树桩用朱红（全图一致）


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold")


# ---------------------------------------------------------------- S14-fig102
def fig102():
    a = pd.read_csv(DATA / "S14_fig102.csv")
    r = pd.read_csv(DATA / "S14_realboost.csv")
    c = pd.read_csv(DATA / "S14_realboost_comp.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.45))
    m = r.m
    ax[0].plot(m, r.test_discrete, color=DISC, label="算法 10.1（误分类率最小的树桩）")
    ax[0].plot(a.m, a.test_err_gini, color=S, lw=1.0, label="算法 10.1（Gini 树桩，同 sklearn）")
    ax[0].plot(m, r.test_real, color=REAL, label="实值树桩（式 (10.32)）")
    ax[0].axhline(a.stump[0], color=sp.CONTEXT, ls=":", lw=0.9)
    ax[0].text(395, a.stump[0] + 0.008, "单个树桩 %.3f" % a.stump[0], ha="right", va="bottom", fontsize=7, color=sp.INK2)
    ax[0].axhline(a.tree244[0], color=sp.CONTEXT, ls=":", lw=0.9)
    ax[0].text(395, a.tree244[0] - 0.008, "244 个终端结点的树 %.3f" % a.tree244[0], ha="right", va="top", fontsize=7, color=sp.INK2)
    ax[0].plot([400], [0.058], marker="x", color=sp.INK, ms=6, mew=1.4, ls="none", label="原书第 400 次")
    ax[0].set(xlabel="迭代次数", ylabel="测试错误率", ylim=(0, 0.5))
    ax[0].legend(fontsize=6.0, loc="upper right", bbox_to_anchor=(1.0, 0.9), labelspacing=0.3, handlelength=1.6)
    tag(ax[0], "(a) 图 10.2 的复现")
    ax[1].plot(m, r.train_discrete, color=DISC, label="误分类率，算法 10.1")
    ax[1].plot(m, r.exp_discrete, color=DISC, ls="--", label="平均指数损失，算法 10.1")
    ax[1].plot(m, r.train_real, color=REAL, label="误分类率，实值树桩")
    ax[1].plot(m, r.exp_real, color=REAL, ls="--", label="平均指数损失，实值树桩")
    z = int(np.argmax(r.train_real.values == 0)) + 1
    ax[1].annotate("第 %d 次起为 0" % z, (z, 0), (z + 25, 0.17), fontsize=7, color=REAL,
                   arrowprops=dict(arrowstyle="->", color=REAL, lw=0.8))
    ax[1].set(xlabel="迭代次数", ylabel="训练集上的值", ylim=(0, 1.12))
    ax[1].legend(fontsize=6.0, loc="upper right", labelspacing=0.3, handlelength=1.8)
    tag(ax[1], "(b) 图 10.3 的复现")
    xs = c.x.values
    keep = np.abs(xs) <= 2.5
    comps = np.array([c["f%d" % j].values for j in range(1, 11)])
    for j in range(10):
        ax[2].plot(xs[keep], comps[j, keep], color=sp.LIGHT, lw=0.8, label="10 个分量 $\\hat f_j(x_j)$" if j == 0 else None)
    mean = comps.mean(0)
    k = np.polyfit(xs ** 2 - 1, mean, 1)
    ax[2].plot(xs[keep], mean[keep], color=REAL, label="10 个分量的平均")
    ax[2].plot(xs[keep], np.polyval(k, xs[keep] ** 2 - 1), color=sp.INK, ls="--", lw=1.0,
               label="$%.2f\\,(x^2 - 1) %+.2f$" % (k[0], k[1]))
    ax[2].set(xlabel="$x_j$", ylabel="$\\hat f_j(x_j)$（已中心化）")
    ax[2].legend(fontsize=6.3, loc="upper center")
    tag(ax[2], "(c) 实值树桩模型的加性分量")
    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "S14-fig102")
    print("S14-fig102：训练误分类率（实值树桩）第 %d 次起为 0；加性分量平均 ≈ %.2f (x^2 - 1) %+.2f" % (z, k[0], k[1]))


# ---------------------------------------------------------------- S14-weights
def weights():
    rng = np.random.default_rng(7)                      # 与 S14_boost.py 第 (2) 部分相同
    X, y = make_data(300, 2, rng)
    g = np.linspace(-2.8, 2.8, 161)
    g1, g2 = np.meshgrid(g, g)
    grid = np.column_stack([g1.ravel(), g2.ravel()])
    o = adaboost_m1(X, y, 100, grid, record_w=(2, 10, 100))
    rb = np.sqrt(chi2.ppf(0.5, 2))
    near = np.abs(np.sqrt((X ** 2).sum(1)) - rb) < 0.3
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.15), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    th = np.linspace(0, 2 * np.pi, 200)
    for a, mm in zip(ax[:3], (2, 10, 100)):
        w = o["w"][mm]
        s = np.clip(9 * w / w.mean(), 1.5, 160)
        f = o["Fte"][mm - 2].reshape(g1.shape)          # 拟合第 mm 个分类器时的 f_{mm-1}
        a.contour(g1, g2, f, levels=[0], colors=[sp.INK], linewidths=0.9)
        a.plot(rb * np.cos(th), rb * np.sin(th), color=sp.CONTEXT, ls="--", lw=0.9)
        for cls, col, mk in ((1, B, "o"), (-1, V, "^")):
            i = y == cls
            a.scatter(X[i, 0], X[i, 1], s=s[i], facecolors="none", edgecolors=col, marker=mk, linewidths=0.6)
        a.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), aspect="equal", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        a.grid(False)
        a.set_xlabel("边界 ±0.3 内 %.0f%% 的点\n占 %.0f%% 的权重" % (100 * near.mean(), 100 * w[near].sum()), fontsize=7)
        tag(a, "(%s) 拟合第 %d 个分类器时" % ("abc"[(2, 10, 100).index(mm)], mm))
    r = pd.read_csv(DATA / "S14_realboost.csv")
    ax[3].plot(r.m, r.err_discrete, color=DISC)
    ax[3].plot(r.m, r.ess_discrete, color=DISC, ls="--")
    ax[3].plot(r.m, r.ess_real, color=REAL, ls="--")
    ax[3].axhline(0.5, color=sp.CONTEXT, ls=":", lw=0.9)
    ax[3].text(395, 0.405, "$\\mathrm{err}_m$，算法 10.1", color=DISC, fontsize=6.5, ha="right", va="top")
    ax[3].text(395, 0.71, "ESS/$N$，算法 10.1", color=DISC, fontsize=6.5, ha="right", va="bottom")
    ax[3].text(395, 0.15, "ESS/$N$，实值树桩", color=REAL, fontsize=6.5, ha="right", va="top")
    ax[3].set(xlabel="迭代次数 $m$", ylim=(0, 1.02))
    tag(ax[3], "(d) 10 维例子")
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "S14-weights")
    print("S14-weights：边界 ±0.3 内 %d 个点（%.0f%%），第 2/10/100 个分类器拟合时权重份额 %s"
          % (near.sum(), 100 * near.mean(), ", ".join("%.0f%%" % (100 * o["w"][mm][near].sum()) for mm in (2, 10, 100))))
    print("            10 维：err_m 第 1/100/400 次 %.3f / %.3f / %.3f；ESS/N 第 100/400 次 算法 10.1 %.2f / %.2f，实值树桩 %.2f / %.2f"
          % (r.err_discrete[0], r.err_discrete[99], r.err_discrete[399], r.ess_discrete[99], r.ess_discrete[399],
             r.ess_real[99], r.ess_real[399]))


# ---------------------------------------------------------------- S14-losses
def losses():
    z = np.linspace(-2, 2, 401)
    L2 = np.log(2)
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9))
    a = ax[0, 0]
    a.plot(z, (z < 0).astype(float), color=sp.CONTEXT, label="误分类")
    a.plot(z, np.exp(-z), color=B, label="指数 $e^{-yf}$")
    a.plot(z, np.log1p(np.exp(-2 * z)) / L2, color=V, label="二项偏差 $\\log(1 + e^{-2yf})/\\log 2$")
    a.plot(z, np.log1p(np.exp(-z)) / L2, color=V, ls="--", lw=1.1, label="原书图 10.4 所画 $\\log(1 + e^{-yf})/\\log 2$")
    a.plot(z, (1 - z) ** 2, color=G, label="平方误差 $(1 - yf)^2$")
    a.plot(z, np.maximum(0, 1 - z), color=P, label="合页 $(1 - yf)_+$")
    zc = z[np.argmin(np.abs(np.log1p(np.exp(-2 * z)) / L2 - np.exp(-z)) + 10 * (z > -0.5))]
    a.plot([zc], [np.exp(-zc)], "o", color=sp.INK, ms=3)
    a.annotate("$yf \\approx %.2f$" % zc, (zc, np.exp(-zc)), (-1.98, 1.6), fontsize=7,
               arrowprops=dict(arrowstyle="->", lw=0.7, color=sp.INK2))
    a.set(xlabel="间隔 $yf$", ylabel="损失（都缩放到过点 (0, 1)）", ylim=(0, 6.2))
    a.legend(fontsize=6.0, loc="upper right", labelspacing=0.3, handlelength=1.8)
    tag(a, "(a) 分类损失")
    a = ax[0, 1]
    a.plot(z, np.exp(-z), color=B, label="指数：$e^{-yf}$")
    a.plot(z, 2 / (1 + np.exp(2 * z)), color=V, label="二项偏差：$2/(1 + e^{2yf})$，上界 2")
    a.plot(z, 2 * (1 - z), color=G, label="平方误差：$2(1 - yf)$")
    a.axhline(0, color=sp.INK2, lw=0.6)
    a.set(xlabel="间隔 $yf$", ylabel="$-\\partial L/\\partial(yf)$", ylim=(-2.2, 6.2))
    a.legend(fontsize=6.3, loc="upper right")
    a.text(1.25, -1.95, "$yf > 1$ 时为负：\n把判对的点往回拉", fontsize=6.5, ha="right", va="bottom", color=G)
    tag(a, "(b) 每个观测分到的“权重”")
    a = ax[1, 0]
    p = np.linspace(0.005, 0.995, 400)
    a.plot(p, 0.5 * np.log(p / (1 - p)), color=V, lw=2.2, label="二项偏差：$\\frac{1}{2}\\log\\frac{p}{1-p}$")
    a.plot(p, 0.5 * np.log(p / (1 - p)), color=B, lw=1.0, ls="--", label="指数：同一条曲线")
    a.plot(p, 2 * p - 1, color=G, label="平方误差：$2p - 1$")
    a.plot(p, np.sign(p - 0.5), color=P, lw=1.0, label="合页：$\\mathrm{sign}(2p - 1)$")
    a.axhline(0, color=sp.INK2, lw=0.6)
    a.axvline(0.5, color=sp.INK2, lw=0.6)
    a.set(xlabel="$p = \\Pr(Y = 1 \\mid x)$", ylabel="总体极小值点 $f^*(x)$", ylim=(-2.2, 2.2))
    a.legend(fontsize=6.3, loc="upper left")
    tag(a, "(c) 各损失在总体上估计的是什么")
    a = ax[1, 1]
    rr = np.linspace(-3, 3, 601)
    d = 1.0
    a.plot(rr, 2 * rr, color=G, label="平方误差：$2r$")
    a.plot(rr, np.sign(rr), color=O, label="绝对损失：$\\mathrm{sign}(r)$")
    a.plot(rr, np.where(np.abs(rr) <= d, 2 * rr, 2 * d * np.sign(rr)), color=B, ls="--",
           label="Huber（$\\delta = 1$）：$2r$ 截断在 $\\pm 2\\delta$")
    a.axhline(0, color=sp.INK2, lw=0.6)
    a.set(xlabel="残差 $r = y - f$", ylabel="$\\psi(r) = -\\partial L/\\partial f$", ylim=(-4.2, 4.2))
    a.legend(fontsize=6.3, loc="upper left")
    tag(a, "(d) 回归损失的 $\\psi$ 函数")
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    sp.save(fig, OUT / "S14-losses")
    print("S14-losses：正确缩放的二项偏差与指数损失相交于 yf ≈ %.3f；yf = -2 时二项偏差 %.2f（原书图上 %.2f），yf = 2 时 %.3f（原书图上 %.3f）"
          % (zc, np.log1p(np.exp(4)) / L2, np.log1p(np.exp(2)) / L2, np.log1p(np.exp(-4)) / L2, np.log1p(np.exp(-2)) / L2))


# ---------------------------------------------------------------- S14-noise
def noise():
    d = pd.read_csv(DATA / "S14_noise.csv")
    d1 = pd.read_csv(DATA / "S14_noise_lr1.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.45))
    for df, ls, mk, lab in ((d, "-", "o", "收缩 0.1、1000 次（5 组数据）"), (d1, "--", "s", "不收缩、400 次（3 组数据）")):
        for loss, col, nm in (("exponential", B, "指数损失"), ("log_loss", V, "二项偏差")):
            q = df[df.loss == loss].groupby("noise").err_min
            ax[0].errorbar(q.mean().index, q.mean().values, yerr=q.std().values, color=col, ls=ls, marker=mk, ms=3,
                           capsize=2, lw=1.1, label="%s，%s" % (nm, lab))
    ax[0].set(xlabel="训练标签翻转比例", ylabel="测试错误率（各次迭代中最小）", ylim=(0.04, 0.2), xticks=[0, 0.05, 0.1, 0.2])
    ax[0].legend(fontsize=6.1, loc="upper left")
    tag(ax[0], "(a) 测试错误率（均值 ± 标准差）")
    dd = d[d.noise > 0]
    for loss, col, nm in (("exponential", B, "指数损失：$e^{-y_i f(x_i)}$"), ("log_loss", V, "二项偏差：$|$负梯度$|$")):
        q = dd[dd.loss == loss].groupby("noise").flip_share
        ax[1].plot(q.mean().index, q.mean().values, color=col, marker="o", ms=3, label=nm)
    nz = np.array([0.05, 0.1, 0.2])
    ax[1].plot(nz, nz, color=sp.CONTEXT, ls=":", label="被翻转的点占样本的比例")
    ax[1].set(xlabel="训练标签翻转比例", ylabel="被翻转的点所占的权重份额", ylim=(0, 0.42), xticks=[0.05, 0.1, 0.2])
    ax[1].legend(fontsize=6.3, loc="upper left")
    tag(ax[1], "(b) 第 1000 次时权重落在哪里")
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S14-noise")
    diff = (d.pivot_table(index=["noise", "rep"], columns="loss", values="err_min").eval("exponential - log_loss")
            .groupby("noise").agg(["mean", "min", "max"]))
    diff1 = (d1.pivot_table(index=["noise", "rep"], columns="loss", values="err_min").eval("exponential - log_loss")
             .groupby("noise").agg(["mean", "min", "max"]))
    print("S14-noise：同一组数据上 指数 − 二项偏差 的最小测试错误率之差（收缩 0.1）：\n%s\n  不收缩：\n%s"
          % (diff.round(4).to_string(), diff1.round(4).to_string()))


# ---------------------------------------------------------------- S14-calib
def calib():
    rng = np.random.default_rng(55)

    def gen(n):
        X = rng.standard_normal((n, 6))
        eta = -1.3 + 0.9 * X[:, 0] + 0.7 * X[:, 1] - 0.6 * X[:, 2] + 0.5 * (X[:, 3] ** 2 - 1)
        p = 1 / (1 + np.exp(-eta))
        return X, np.where(rng.random(n) < p, 1, -1), p

    X, y, _ = gen(2000)
    Xt, yt, pt = gen(20000)
    M = 400
    o = adaboost_m1(X, y, M, Xt)
    gbd = GradientBoostingClassifier(loss="log_loss", max_depth=1, learning_rate=0.1, n_estimators=M, random_state=0).fit(X, y)
    gbe = GradientBoostingClassifier(loss="exponential", max_depth=1, learning_rate=0.1, n_estimators=M, random_state=0).fit(X, y)
    expit = lambda u: 1 / (1 + np.exp(-u))  # noqa: E731
    yt01 = (yt == 1).astype(int)

    def slope(ph):
        ph = np.clip(ph, 1e-9, 1 - 1e-9)
        lp = np.log(ph / (1 - ph)).reshape(-1, 1)
        return LogisticRegression(C=1e8).fit(lp, yt01).coef_[0, 0]

    def curve(ph, nb=10):
        q = np.quantile(ph, np.linspace(0, 1, nb + 1))
        b = np.clip(np.searchsorted(q, ph, side="right") - 1, 0, nb - 1)
        return np.array([ph[b == k].mean() for k in range(nb)]), np.array([yt01[b == k].mean() for k in range(nb)])

    m0 = 200
    F = o["Fte"][m0 - 1]                                   # sum alpha_m G_m = 2 f
    cands = [("算法 10.1，$1/(1 + e^{-F})$", expit(F), DISC, "-", "o"),
             ("误用 $1/(1 + e^{-2F})$", expit(2 * F), P, "--", "^"),
             ("GB，二项偏差，收缩 0.1", expit(list(gbd.staged_decision_function(Xt))[m0 - 1].ravel()), V, "-", "s")]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax[0].plot([0, 1], [0, 1], color=sp.CONTEXT, ls=":", lw=0.9)
    rows = []
    for nm, ph, col, ls, mk in cands:
        xp, yo = curve(ph)
        ax[0].plot(xp, yo, color=col, ls=ls, marker=mk, ms=3, lw=1.1, label=nm)
        rows.append((nm, roc_auc_score(yt01, ph), np.mean((ph - yt01) ** 2), slope(ph), np.mean((ph < 0.02) | (ph > 0.98))))
    ax[0].set(xlabel="预测概率（按十分位分组的均值）", ylabel="实际发生率", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax[0].legend(fontsize=6.0, loc="lower right", bbox_to_anchor=(1.03, -0.01), labelspacing=0.3, handlelength=1.5)
    tag(ax[0], "(a) 第 %d 次迭代的校准曲线" % m0)
    ms = np.unique(np.r_[np.arange(10, M + 1, 10)])
    sd = [slope(expit(o["Fte"][k - 1])) for k in ms]
    stg_d = list(gbd.staged_decision_function(Xt))
    stg_e = list(gbe.staged_decision_function(Xt))
    # sklearn 的指数损失：decision_function 即 f（半对数比值尺度），概率为 expit(2 f)
    sgd = [slope(expit(stg_d[k - 1].ravel())) for k in ms]
    sge = [slope(expit(2 * stg_e[k - 1].ravel())) for k in ms]
    ax[1].plot(ms, sd, color=DISC, label="算法 10.1（不收缩）")
    ax[1].plot(ms, sge, color=B, ls="--", lw=1.1, label="梯度 boosting，指数损失，收缩 0.1")
    ax[1].plot(ms, sgd, color=V, label="梯度 boosting，二项偏差，收缩 0.1")
    ax[1].axhline(1, color=sp.CONTEXT, ls=":", lw=0.9)
    ax[1].set(xlabel="迭代次数", ylabel="校准斜率", ylim=(0.5, 2.0))
    ax[1].legend(fontsize=6.2, loc="upper right")
    tag(ax[1], "(b) 校准斜率（1 为理想，< 1 为过度自信）")
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "S14-calib")
    print("S14-calib：发生率 训练 %.3f / 测试 %.3f；真实概率的 AUC %.3f、Brier %.4f"
          % ((y == 1).mean(), yt01.mean(), roc_auc_score(yt01, pt), np.mean((pt - yt01) ** 2)))
    for nm, auc, br, sl, ext in rows:
        print("  第 %d 次 %-40s AUC %.3f  Brier %.4f  校准斜率 %.2f  预测 <2%% 或 >98%% 的比例 %.3f" % (m0, nm, auc, br, sl, ext))
    print("  校准斜率 第 50/200/400 次：算法 10.1 %.2f / %.2f / %.2f；GB 指数 %.2f / %.2f / %.2f；GB 偏差 %.2f / %.2f / %.2f"
          % tuple(v[list(ms).index(k)] for v in (sd, sge, sgd) for k in (50, 200, 400)))


if __name__ == "__main__":
    fig102()
    weights()
    losses()
    noise()
    calib()
