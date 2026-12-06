"""S07（第 7 章 7.10–7.12 节）补充图。运行：python3 code/supfig_S07.py（任意目录均可，约 1 分钟）。
输出 figures/sup/S07-*.pdf/.png。
  S07-kfold      ：学习曲线与 K 的选择（数据来自 code/S07_supfig_data.R → code/data/S07_learning_curve.csv、S07_kfold.csv）
  S07-leakage    ：7.10.2 节的错误做法随筛选个数 q、候选变量数 p 的变化（numpy 模拟）
  S07-bootfamily ：7.11 节四种自助法估计量与训练误差随 k 近邻复杂度的变化（numpy 模拟）
  S07-negcorr    ：7.12 节 CV 与条件误差的相关：常数模型的两种结局分布，以及外部验证（部分数据来自 S07_kfold.csv）
"""
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
rng = np.random.default_rng(20261204)
warnings.filterwarnings("ignore")


def read_csv(name):
    return np.genfromtxt(DATA / name, delimiter=",", names=True)


# ---- 1. S07-kfold：学习曲线与 K 的选择（reg/linear 情景，大小为 10 的最优子集，N = 80） ----
lc = read_csv("S07_learning_curve.csv")
kf = read_csv("S07_kfold.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1]))
a1.plot(lc["n"], lc["Err"], color=sp.INK, lw=1.2, marker="o", ms=2.5)
Err80 = lc["Err"][lc["n"] == 80][0]
marks = [(40, "K=2"), (64, "K=5"), (72, "K=10"), (79, "留一")]
cols = [sp.VERMILLION, sp.ORANGE, sp.GREEN, sp.BLUE]
for (n, lab), c in zip(marks, cols):
    e = lc["Err"][lc["n"] == n][0]
    a1.plot([n, n], [Err80, e], color=c, lw=1.6)
    a1.plot(n, e, "o", color=c, ms=4, label=f"{lab}：每折训练 {n} 个")
a1.legend(loc="upper right", fontsize=7.2, handletextpad=0.3, borderaxespad=0.3)
a1.axhline(Err80, color=sp.CONTEXT, lw=0.8, ls="--")
a1.text(200, Err80 + 0.004, "N = 80 时的 Err", color=sp.INK2, fontsize=7.5, ha="right", va="bottom")
a1.set_xlabel("训练集大小 n")
a1.set_ylabel("期望测试误差 Err(n)")
a1.set_title("学习曲线：每折只用 (K-1)N/K 个观测训练")
a1.set_xlim(20, 205)
Ks = ["CV2", "CV5", "CV10", "CVN"]
D = [kf[k] - kf["ErrT"] for k in Ks]
bp = a2.boxplot(D, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=sp.INK, lw=1))
for patch, c in zip(bp["boxes"], cols):
    patch.set_facecolor(c)
    patch.set_alpha(0.35)
    patch.set_edgecolor(c)
for i, (d, (n, _), c) in enumerate(zip(D, marks, cols), start=1):
    a2.plot(i, d.mean(), "D", color=c, ms=4)
    pred = lc["Err"][lc["n"] == n][0] - Err80
    a2.plot(i + 0.33, pred, "x", color=sp.INK, ms=5, mew=1.2)
a2.axhline(0, color=sp.CONTEXT, lw=0.8, ls="--")
a2.set_xticks([1, 2, 3, 4], ["K=2", "K=5", "K=10", "留一"])
a2.set_ylabel("CV 估计减去条件误差 Err$_T$")
a2.set_title("200 个训练集上 CV 的偏离")
a2.plot([], [], "D", color=sp.INK2, ms=4, label="平均偏离")
a2.plot([], [], "x", color=sp.INK, ms=5, mew=1.2, label="由左图学习曲线算出的偏倚")
a2.legend(loc="upper right", fontsize=7, handletextpad=0.3)
fig.tight_layout(w_pad=1.5)
sp.save(fig, OUT / "S07-kfold")
sd = [d.std(ddof=1) for d in D]
print("S07-kfold：平均偏离", np.round([d.mean() for d in D], 4), "标准差", np.round(sd, 4),
      "学习曲线预测的偏倚", np.round([lc["Err"][lc["n"] == n][0] - Err80 for n, _ in marks], 4))


# ---- 2. S07-leakage：错误做法、正确做法、无监督筛选，随 q 与 p 变化 ----
N, K = 50, 5
y = np.repeat([0, 1], N // 2)


def topq_corr(X, yy, q):
    Xc = X - X.mean(0)
    r = Xc.T @ (yy - yy.mean()) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt(((yy - yy.mean()) ** 2).sum()))
    return np.argsort(-r)[:q]                     # 带符号的相关，同 code/S07_cv_sims.R


def nn1_err(Xtr, ytr, Xte, yte):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    return (ytr[d.argmin(1)] != yte).sum()


def cv_three(X, q):
    fold = rng.permutation(np.arange(N) % K)
    s_all = topq_corr(X, y, q)
    s_var = np.argsort(-X.var(0))[:q]
    e = np.zeros(3)
    for k in range(K):
        te, tr = fold == k, fold != k
        s_in = topq_corr(X[tr], y[tr], q)
        for j, s in enumerate((s_all, s_in, s_var)):
            e[j] += nn1_err(X[tr][:, s], y[tr], X[te][:, s], y[te])
    return e / N


qs = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000]
REP = 30
resq = np.array([[cv_three(rng.standard_normal((N, 5000)), q) for _ in range(REP)] for q in qs])   # q x REP x 3
ps = [10, 20, 50, 100, 500, 1000, 5000]
resp = np.array([[cv_three(rng.standard_normal((N, p)), 5) for _ in range(REP)] for p in ps])
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
labs = ["错误做法：先用全部样本按相关筛选", "正确做法：每折内重新筛选", "先用全部样本按方差筛选（不看类别）"]
for ax, xs, res in [(b1, qs, resq), (b2, ps, resp)]:
    for j, (lab, c, m) in enumerate(zip(labs, [sp.VERMILLION, sp.BLUE, sp.GREEN], ["o", "s", "^"])):
        if ax is b2 and j == 2:
            continue
        mu, se = res[:, :, j].mean(1), res[:, :, j].std(1, ddof=1) / np.sqrt(REP)
        ax.plot(xs, mu, marker=m, ms=3, color=c, label=lab)
        ax.fill_between(xs, mu - se, mu + se, color=c, alpha=0.15, lw=0)
    ax.axhline(0.5, color=sp.CONTEXT, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(xs[::2] if ax is b1 else xs, [str(v) for v in (xs[::2] if ax is b1 else xs)])
    ax.minorticks_off()
    ax.set_ylim(-0.02, 0.62)
    ax.set_ylabel("5 折 CV 错误率")
b1.set_xlabel("保留的变量个数 q（p = 5000）")
b1.set_title("原书设定：N = 50，变量与类别无关")
b1.annotate("原书 q = 100：3%", xy=(100, resq[6, :, 0].mean()), xytext=(2.2, 0.05), fontsize=7.5, color=sp.INK2,
            arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7))
b2.set_xlabel("候选变量个数 p（只保留 q = 5 个）")
b2.set_title("候选变量不多时也会偏低")
h, l = b1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.02), handlelength=1.6,
           columnspacing=1.0)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
sp.save(fig, OUT / "S07-leakage")
print("S07-leakage：q =", qs)
print("  错误", np.round(resq[:, :, 0].mean(1), 3))
print("  正确", np.round(resq[:, :, 1].mean(1), 3))
print("  方差筛选", np.round(resq[:, :, 2].mean(1), 3))
print("  p =", ps, "错误", np.round(resp[:, :, 0].mean(1), 3), "正确", np.round(resp[:, :, 1].mean(1), 3))


# ---- 3. S07-bootfamily：四种自助法估计量与训练误差随 k 近邻复杂度变化 ----
def knn_pred(D, ylab, k):
    """D: (m, n) 距离；ylab: 训练标签（可含重复观测）；多数票，k 为奇数无平票。"""
    idx = np.argpartition(D, k - 1, axis=1)[:, :k] if k < D.shape[1] else np.tile(np.arange(D.shape[1]), (D.shape[0], 1))
    return (ylab[idx].mean(1) > 0.5).astype(int)


def boot_family(signal, n=50, dim=10, ks=(1, 3, 5, 9, 15, 25), B=50, n_test=2000):
    X = rng.uniform(size=(n, dim))
    yy = (X[:, 0] > 0.5).astype(int) if signal else rng.permutation(np.repeat([0, 1], n // 2))
    Xt = rng.uniform(size=(n_test, dim))
    yt = (Xt[:, 0] > 0.5).astype(int) if signal else rng.integers(0, 2, n_test)
    Dtr = ((X[:, None] - X[None]) ** 2).sum(-1)
    Dte = ((Xt[:, None] - X[None]) ** 2).sum(-1)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    out = []
    for k in ks:
        ErrT = (knn_pred(Dte, yy, k) != yt).mean()
        fit = knn_pred(Dtr, yy, k)
        err = (fit != yy).mean()
        L = np.zeros((B, n))
        inb = np.zeros((B, n), bool)
        for b, ib in enumerate(boots):
            L[b] = knn_pred(Dtr[:, ib], yy[ib], k) != yy
            inb[b, np.unique(ib)] = True
        boot = L.mean()
        e1 = np.nanmean([L[~inb[:, i], i].mean() if (~inb[:, i]).any() else np.nan for i in range(n)])
        e632 = 0.368 * err + 0.632 * e1
        p1, q1 = yy.mean(), fit.mean()
        gam = p1 * (1 - q1) + (1 - p1) * q1                                # (7.59)
        e1p = min(e1, gam)                                                 # Efron 与 Tibshirani（1997）的截断
        R = (e1p - err) / (gam - err) if (e1 > err and gam > err) else 0.0
        e632p = e632 + (e1p - err) * 0.368 * 0.632 * R / (1 - 0.368 * R)
        out.append((ErrT, err, boot, e1, e632, e632p))
    return np.array(out)


ks = (1, 3, 5, 9, 15, 25)
RB = 60
bf = {s: np.mean([boot_family(s, ks=ks) for _ in range(RB)], 0) for s in (True, False)}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
names = ["真实 Err（测试集）", "训练误差 $\\overline{\\mathrm{err}}$", "$\\widehat{\\mathrm{Err}}_{\\mathrm{boot}}$",
         "留一自助 $\\widehat{\\mathrm{Err}}^{(1)}$", "0.632", "0.632+"]
sty = [dict(color=sp.INK, lw=2.0), dict(color=sp.CONTEXT, lw=1.0, ls=":"), dict(color=sp.PURPLE, lw=1.1, ls="-."),
       dict(color=sp.SKY, lw=1.3, ls="--"), dict(color=sp.ORANGE, lw=1.4), dict(color=sp.BLUE, lw=1.4, marker="o", ms=2.5)]
xpos = np.arange(len(ks))
for ax, s, ttl in [(axs[0], True, "有信号：Y = 1(X$_1$ > 1/2)"), (axs[1], False, "无信号：类别与输入独立")]:
    for j in range(6):
        ax.plot(xpos, bf[s][::-1, j], label=names[j], **sty[j])
    ax.set_xticks(xpos, [str(k) for k in ks[::-1]])
    ax.set_xlabel("近邻个数 k（向右模型越复杂）")
    ax.set_title(ttl)
axs[0].set_ylabel("误分类率（60 个训练集平均）")
for v, lab in [(0.5, "0.5"), (0.316, "0.316"), (0.184, "0.184")]:
    axs[1].annotate(lab, xy=(xpos[-1], v), xytext=(xpos[-1] + 0.25, v), fontsize=7, color=sp.INK2, va="center")
axs[1].set_xlim(-0.3, xpos[-1] + 0.9)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=7.2, bbox_to_anchor=(0.5, -0.01), handlelength=1.8, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
sp.save(fig, OUT / "S07-bootfamily")
for s in (True, False):
    print("S07-bootfamily", "有信号" if s else "无信号", "k =", ks)
    for j, nm in enumerate(["ErrT", "err", "boot", "e1", "e632", "e632p"]):
        print(f"  {nm:6s}", np.round(bf[s][:, j], 3))


# ---- 4. S07-negcorr：CV 与条件误差的相关 ----
Nn, RR = 80, 400
c2 = (Nn / (Nn - 1)) ** 2
yb = rng.integers(0, 2, (RR, Nn))
m = yb.mean(1)
ErrT_b, CV_b = 0.25 + (m - 0.5) ** 2, c2 * m * (1 - m)
yg = rng.standard_normal((RR, Nn))
mg = yg.mean(1)
ErrT_g, CV_g = 1 + mg ** 2, c2 * yg.var(1)
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.45))
for ax, x, yv, ttl in [(axs[0], ErrT_b, CV_b, "常数模型，Y 为 0/1（各半）"),
                       (axs[1], ErrT_g, CV_g, "常数模型，Y ~ N(0, 1)")]:
    ax.scatter(x, yv, s=6, color=sp.BLUE, alpha=0.5, lw=0)
    lo, hi = min(x.min(), yv.min()), max(x.max(), yv.max())
    ax.plot([lo, hi], [lo, hi], color=sp.CONTEXT, lw=0.8, ls="--")
    ax.set_title(ttl)
    ax.set_xlabel("条件误差 Err$_T$")
    ax.text(0.04, 0.95, f"r = {np.corrcoef(x, yv)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=8)
axs[0].set_ylabel("留一 CV 估计")
ax = axs[2]
ax.scatter(kf["ErrT"], kf["CV10"], s=6, color=sp.BLUE, alpha=0.55, lw=0,
           label=f"10 折 CV（r = {np.corrcoef(kf['ErrT'], kf['CV10'])[0, 1]:.2f}）")
ax.scatter(kf["ErrT"], kf["ext"], s=6, color=sp.VERMILLION, alpha=0.55, lw=0,
           label=f"200 例外部验证（r = {np.corrcoef(kf['ErrT'], kf['ext'])[0, 1]:.2f}）")
lo, hi = 0.06, 0.24
ax.plot([lo, hi], [lo, hi], color=sp.CONTEXT, lw=0.8, ls="--")
ax.set_xlim(0.07, 0.2)
ax.set_title("图 7.3 reg/linear，子集大小 10")
ax.set_xlabel("条件误差 Err$_T$")
ax.set_ylabel("误差估计")
ax.legend(loc="upper left", fontsize=6.8, handletextpad=0.1, borderaxespad=0.2, markerscale=1.5)
fig.tight_layout(w_pad=1.0)
sp.save(fig, OUT / "S07-negcorr")
print("S07-negcorr：r(0/1) = %.3f，r(正态) = %.3f，r(CV10) = %.3f，r(外部) = %.3f；sd(ErrT) = %.4f"
      % (np.corrcoef(ErrT_b, CV_b)[0, 1], np.corrcoef(ErrT_g, CV_g)[0, 1],
         np.corrcoef(kf["ErrT"], kf["CV10"])[0, 1], np.corrcoef(kf["ErrT"], kf["ext"])[0, 1], kf["ErrT"].std(ddof=1)))
