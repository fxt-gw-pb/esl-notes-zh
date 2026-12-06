"""V3 记分牌（第三版）的图和表。运行：python3 code/V3_scoreboard_fig.py（几秒）；先运行 code/V3_scoreboard.R 生成 code/data/V3_*.csv。
输出 figures/sup/V3-lowdim、V3-singh、V3-nci（.pdf/.png），以及 sections/V3_tab.tex（记分牌 E–H 四张表）。
  V3-lowdim：(a)(b) SAheart 的 AUC、Brier 与全变量 logistic 之差（卷二各方法灰色、本卷方法彩色；分折相同，可以配对比较）；
             (c) SAheart 校准曲线（第 1 次重复的样本外预测，lowess）；(d) prostate 的 MSE 与最小二乘之差。
  V3-singh：(a)(b) 各方法 AUC、Brier 与岭 logistic 之差；(c) 校准曲线；(d) 基因集合的稳定性与基因数；(e) 错误做法对照。
  V3-nci：(a) 与 8 个主要类别的调整 Rand 指数；(b) 子抽样稳定性：nci 与零数据；(c) 平均轮廓宽度：nci 与零数据。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
DATA = HERE / "code" / "data"
V2DATA = HERE.parent / "2_非线性方法与集成" / "code" / "data"
OUT = HERE / "figures" / "sup"

SA2 = {"nspline": "自然样条 logistic", "gam": "GAM", "tree": "分类树", "mars": "MARS", "rf": "随机森林", "boost": "boosting"}
SA3 = {"logit": "logistic（全变量）", "svm_lin": "线性核 SVM", "svm_rbf": "Gaussian 核 SVM", "klr": "Gaussian 核 logistic 回归"}
PR2 = {"gam": "GAM", "tree": "回归树", "mars": "MARS", "rf": "随机森林", "boost": "boosting"}
PR3 = {"ls": "最小二乘", "svr": "Gaussian 核 SVR", "krr": "Gaussian 核岭回归"}
SG = {"ridge": "岭 logistic", "lasso": "lasso logistic", "enet": "弹性网 logistic", "nsc": "最近收缩质心", "dlda": "对角 LDA",
      "svm_lin": "线性核 SVM", "svm_rbf": "Gaussian 核 SVM", "rf": "随机森林", "spc": "监督主成分"}
NC = {"km": "K 均值", "km_pc10": "K 均值（前 10 个主成分）", "ward": "Ward 法", "complete": "全连接", "avg_cor": "平均连接（相关距离）"}
COL = {"logit": sp.INK, "ls": sp.INK, "svm_lin": sp.VERMILLION, "svm_rbf": sp.ORANGE, "klr": sp.BLUE, "svr": sp.ORANGE, "krr": sp.BLUE,
       "ridge": sp.INK, "lasso": sp.SKY, "enet": sp.BLUE, "nsc": sp.GREEN, "dlda": "#7FB77E", "rf": sp.PURPLE, "spc": sp.INK2}
GREY = sp.CONTEXT


def forest(ax, rows, xlab, title):
    """rows：[(标签, d, lo, hi, 颜色), ...]，自上而下画。"""
    n = len(rows)
    for i, (lab, d, lo, hi, c) in enumerate(rows):
        y = n - 1 - i
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=c, ms=3.8, capsize=2, lw=1.0)
    ax.axvline(0, color=sp.CONTEXT, lw=0.8)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=7)
    ax.set_xlabel(xlab)
    ax.set_title(title, fontsize=7.8)


def cal_curves(ax, pred, y, keys, names, tab, xmax=1.0, col="slope"):
    for k in keys:
        sm = lowess(y, pred[k].to_numpy(), frac=0.6, return_sorted=True)
        sl = tab.loc[k, col]
        lab = f"{names[k]}：{sl:.2f}" if sl < 10 else f"{names[k]}：＞10"
        ax.plot(sm[:, 0], sm[:, 1], color=COL[k], lw=1.2, label=lab)
    ax.plot([0, xmax], [0, xmax], color=sp.CONTEXT, lw=0.8, ls="--")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax)


# ---------------- 低维：SAheart 与 prostate ----------------
m2 = pd.read_csv(V2DATA / "V2_saheart_metrics.csv").set_index("model")
m3 = pd.read_csv(DATA / "V3_saheart_metrics.csv").set_index("model")
q2 = pd.read_csv(V2DATA / "V2_prostate_metrics.csv").set_index("model")
q3 = pd.read_csv(DATA / "V3_prostate_metrics.csv").set_index("model")
assert abs(m2.loc["logit", "auc"] - m3.loc["logit", "auc"]) < 1e-9 and abs(q2.loc["ls", "mse"] - q3.loc["ls", "mse"]) < 1e-9
pred = pd.read_csv(DATA / "V3_saheart_pred.csv")
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
for ax, col, xl, ttl in ((axs[0, 0], "dauc", "AUC 之差（95% 区间）", f"(a) SAheart：AUC 与全变量 logistic 比（其 {m3.loc['logit', 'auc']:.3f}）"),
                         (axs[0, 1], "dbrier", "Brier 之差（95% 区间）", f"(b) SAheart：Brier（参照 {m3.loc['logit', 'brier']:.3f}）")):
    rows = [(SA3[k], m3.loc[k, col], m3.loc[k, col + "_lo"], m3.loc[k, col + "_hi"], COL[k]) for k in ("svm_lin", "svm_rbf", "klr")]
    rows += [(SA2[k] + "（卷二）", m2.loc[k, col], m2.loc[k, col + "_lo"], m2.loc[k, col + "_hi"], GREY) for k in SA2]
    forest(ax, rows, xl, ttl)
axs[0, 1].set_yticklabels([])
ax = axs[1, 0]
cal_curves(ax, pred, pred["chd"].to_numpy(), list(SA3), SA3, m3, xmax=0.9)
ax.set_xlabel("样本外预测概率")
ax.set_ylabel("实际患病比例（lowess）")
ax.set_title("(c) SAheart：校准（第 1 次重复）", fontsize=7.8)
ax.legend(fontsize=6.0, loc="upper left", title="校准斜率（20 次重复平均）", title_fontsize=6.2)
rows = [(PR3[k], q3.loc[k, "dmse"], q3.loc[k, "dmse_lo"], q3.loc[k, "dmse_hi"], COL[k]) for k in ("svr", "krr")]
rows += [(PR2[k] + "（卷二）", q2.loc[k, "dmse"], q2.loc[k, "dmse_lo"], q2.loc[k, "dmse_hi"], GREY) for k in PR2]
forest(axs[1, 1], rows, "MSE 之差（95% 区间）", f"(d) prostate：与最小二乘比（其 MSE = {q3.loc['ls', 'mse']:.3f}）")
fig.tight_layout()
sp.save(fig, OUT / "V3-lowdim")

# ---------------- 高维：singh2002 ----------------
g = pd.read_csv(DATA / "V3_singh_metrics.csv").set_index("model")
gp = pd.read_csv(DATA / "V3_singh_pred.csv")
st = pd.read_csv(DATA / "V3_singh_stab.csv").set_index("model")
lk = pd.read_csv(DATA / "V3_singh_leak.csv")
fig = plt.figure(figsize=(7.4, 5.2))
gs = fig.add_gridspec(2, 6)
a1, a2, a3 = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
a4, a5 = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])
others = [k for k in SG if k != "ridge"]
for ax, col, xl, ttl in ((a1, "dauc", "AUC 之差（95% 区间）", f"(a) AUC：与岭 logistic 比（其 {g.loc['ridge', 'auc']:.3f}）"),
                         (a2, "dbrier", "Brier 之差（95% 区间）", f"(b) Brier（参照 {g.loc['ridge', 'brier']:.3f}）")):
    forest(ax, [(SG[k], g.loc[k, col], g.loc[k, col + "_lo"], g.loc[k, col + "_hi"], COL[k]) for k in others], xl, ttl)
a2.set_yticklabels([])
cal_curves(a3, gp, gp["y"].to_numpy(), ["ridge", "enet", "nsc", "dlda", "rf", "spc"], SG, g, col="slope_med")
a3.set_xlabel("样本外预测概率")
a3.set_ylabel("实际患癌比例（lowess）")
a3.set_title("(c) 校准（第 1 次重复）", fontsize=7.8)
a3.legend(fontsize=5.6, loc="upper left", title="校准斜率", title_fontsize=6.0)
NAMES_ST = {"nsc": "最近收缩质心", "lasso": "lasso", "enet": "弹性网", "bh": "BH（$q = 0.1$）"}
COL_ST = {"nsc": sp.GREEN, "lasso": sp.SKY, "enet": sp.BLUE, "bh": sp.INK2}
OFF_ST = {"nsc": (4, -11), "lasso": (4, 5), "enet": (4, 6), "bh": (-4, 5)}  # 弹性网与最近收缩质心的点几乎重合，标签一上一下
for k in NAMES_ST:
    a4.errorbar(np.log10(st.loc[k, "k_med"]), st.loc[k, "stability"],
                xerr=[[np.log10(st.loc[k, "k_med"]) - np.log10(max(st.loc[k, "k_min"], 1))], [np.log10(st.loc[k, "k_max"]) - np.log10(st.loc[k, "k_med"])]],
                fmt="o", color=COL_ST[k], ms=5, capsize=2, lw=1.0)
    a4.annotate(NAMES_ST[k], (np.log10(st.loc[k, "k_med"]), st.loc[k, "stability"]), xytext=OFF_ST[k], textcoords="offset points", fontsize=6.8,
                color=COL_ST[k], ha="right" if OFF_ST[k][0] < 0 else "left")
a4.set_xticks([0, 1, 2, 3], ["1", "10", "100", "1000"])
a4.set_xlim(0.5, 3.2)
a4.set_ylim(0, 1)
a4.set_xlabel("选中的基因数（中位数，横线为最小–最大）")
a4.set_ylabel("稳定性（Nogueira 指数）")
a4.set_title("(d) 100 个训练折上选出的基因集合有多稳定", fontsize=7.8)
labs = [("perm_wrong", "标签置换\n全样本挑基因"), ("perm_right", "标签置换\n训练折内挑"),
        ("real_wrong", "真实标签\n全样本挑基因"), ("real_right", "真实标签\n训练折内挑")]
for i, (c, lab) in enumerate(labs):
    v = lk[c].to_numpy()
    a5.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=7, color=sp.VERMILLION if "wrong" in c else sp.BLUE, alpha=0.8)
    a5.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=sp.INK, lw=1.2)
a5.axhline(0.5, color=sp.CONTEXT, lw=0.8, ls="--")
a5.set_xticks(range(4), [l for _, l in labs], fontsize=6.3)
a5.set_ylim(0.4, 1.02)
a5.set_ylabel("交叉验证 AUC（20 次重复）")
a5.set_title("(e) 错误做法：用全部样本挑 50 个基因", fontsize=7.8)
fig.tight_layout()
sp.save(fig, OUT / "V3-singh")

# ---------------- 无监督：nci ----------------
u = pd.read_csv(DATA / "V3_nci_metrics.csv").set_index("method")
keys = list(NC)
fig, (b1, b2, b3) = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})
b1.barh(range(len(keys))[::-1], [u.loc[k, "ari"] for k in keys], color=sp.BLUE, height=0.55)
b1.set_yticks(range(len(keys))[::-1], [NC[k] for k in keys], fontsize=7)
b1.set_xlim(0, 1)
b1.set_xlabel("调整 Rand 指数")
b1.set_title("(a) 与 8 个主要类别的一致程度", fontsize=7.8)
for ax, c_real, c_null, ttl, yl in ((b2, "stab", "stab_null", "(b) 子抽样稳定性", "子样本与全样本聚类的调整 Rand 指数"),
                                    (b3, "sil", "sil_null", "(c) 平均轮廓宽度", "平均轮廓宽度")):
    x = np.arange(len(keys))
    ax.scatter(x, [u.loc[k, c_real] for k in keys], color=sp.BLUE, s=22, label="nci", zorder=3)
    ax.scatter(x, [u.loc[k, c_null] for k in keys], color=sp.VERMILLION, marker="s", s=18, label="零数据（单个正态峰）", zorder=3)
    for i, k in enumerate(keys):
        ax.plot([i, i], [u.loc[k, c_null], u.loc[k, c_real]], color=sp.LIGHT, lw=1.0, zorder=1)
        if c_null == "sil_null":   # 误差线：20 份零数据的平均到最大值
            ax.errorbar(i, u.loc[k, c_null], yerr=[[0], [u.loc[k, "sil_null_max"] - u.loc[k, c_null]]], color=sp.VERMILLION, capsize=2, lw=0.9, zorder=2)
    ax.set_xticks(x, ["K 均值", "K 均值\nPC10", "Ward", "全连接", "平均\n相关"], fontsize=6.5)
    ax.set_ylabel(yl, fontsize=7)
    ax.set_title(ttl, fontsize=7.8)
b2.set_ylim(0, 1)
b3.set_ylim(0, max(u["sil"].max(), u["sil_null"].max()) * 1.45)
b3.legend(fontsize=6.0, loc="upper left")
fig.tight_layout()
sp.save(fig, OUT / "V3-nci")

# ---------------- 表（写入 sections/V3_tab.tex，由本脚本生成，勿手改） ----------------
f3 = lambda v: f"{v:.3f}"  # noqa: E731
f2 = lambda v: f"{v:.2f}"  # noqa: E731
num = lambda v: (f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}")  # noqa: E731
sgn = lambda v: (f"$+${v:.3f}" if v > 0.0005 else (f"$-${abs(v):.3f}" if v < -0.0005 else "0.000"))  # noqa: E731
diff = lambda d, lo, hi: f"{sgn(d)}（{num(lo)}，{num(hi)}）"  # noqa: E731
slope_txt = lambda v: f2(v) if v < 10 else "＞10"  # noqa: E731


def _fmt(x):
    x = float(x)
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 or x >= 100 else f"{x:.1f}"


def cx(v):
    if not isinstance(v, str) or not v.strip():
        return "--"
    nums = re.findall(r"[0-9.]+(?:e[+-]?[0-9]+)?", v)
    if len(nums) != 3:
        return v.replace("--", "–")
    med, lo, hi = (_fmt(t) for t in nums)
    return f"{med}（{lo}–{hi}）"


tune_sa = {"logit": "--", "svm_lin": "$C$（CV）", "svm_rbf": r"$C$、$\gamma$（CV）", "klr": r"$\gamma$、$\lambda$（CV）"}
rows_sa = []
for k in SA3:
    r = m3.loc[k]
    d = "（参照）" if k == "logit" else diff(r.dauc, r.dauc_lo, r.dauc_hi)
    rows_sa.append(f"{SA3[k]} & {tune_sa[k]} & {'--' if k in ('logit', 'klr') else cx(r.cx)} & {f3(r.auc)} & {d} & {f3(r.sbrier)} & {f2(r.slope)} \\\\")
tune_pr = {"ls": "--", "svr": r"$C$、$\gamma$（CV）", "krr": r"$\gamma$、$\lambda$（CV）"}
rows_pr = []
for k in PR3:
    r = q3.loc[k]
    d = "（参照）" if k == "ls" else diff(r.dmse, r.dmse_lo, r.dmse_hi)
    rows_pr.append(f"{PR3[k]} & {tune_pr[k]} & {cx(r.cx) if k == 'svr' else '--'} & {f3(r.mse)} & {d} & {f2(r.r2)} & {f2(r.slope)} \\\\")
rows_sg = []
for k in SG:
    r = g.loc[k]
    d = "（参照）" if k == "ridge" else diff(r.dauc, r.dauc_lo, r.dauc_hi)
    genes = "6033" if k in ("ridge", "dlda", "svm_lin", "svm_rbf", "rf") else cx(r.genes)
    rows_sg.append(f"{SG[k]} & {genes} & {f3(r.auc)} & {d} & {num(r.sbrier)} & {slope_txt(r.slope_med)} & {100 * r.extreme:.0f}\\% \\\\")
rows_nc = []
for k in NC:
    r = u.loc[k]
    rep = ("是" if r.k562_same else "否") + "／" + ("是" if r.mcf7_same else "否")
    rows_nc.append(f"{NC[k]} & {f2(r.ari)} & {f2(r.stab)} & {f2(r.stab_null)} & {f3(r.sil)} & {f3(r.sil_null)} & {rep} \\\\")
TAB = r"""%% 由 code/V3_scoreboard_fig.py 生成，勿手改。
\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 E\quad SAheart（与记分牌 C 同一套分折；复杂度为支持向量个数）}
\begin{tabular}{@{}lllcccc@{}}
\toprule
模型 & 调参 & 复杂度 & AUC & 与 logistic 之差（95\% 区间） & 尺度化 Brier & 校准斜率 \\
\midrule
""" + "\n".join(rows_sa) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 F\quad prostate（与记分牌 D 同一套分折；复杂度为支持向量个数）}
\begin{tabular}{@{}lllcccc@{}}
\toprule
方法 & 调参 & 复杂度 & MSE & 与最小二乘之差（95\% 区间） & $R^2$ & 校准斜率 \\
\midrule
""" + "\n".join(rows_pr) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 G\quad singh2002（$N = 102$，癌 52 例；6033 个基因；20 次重复的 5 折交叉验证）}
\begin{tabular}{@{}llccccc@{}}
\toprule
方法 & 用到的基因数 & AUC & 与岭 logistic 之差（95\% 区间） & 尺度化 Brier & 校准斜率 & 极端概率 \\
\midrule
""" + "\n".join(rows_sg) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 H\quad nci 聚类（64 株细胞系，6830 个基因，$K = 8$）}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & 调整 Rand 指数 & \multicolumn{2}{c}{子抽样稳定性} & \multicolumn{2}{c}{平均轮廓宽度} & 技术重复 \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
方法 & （8 个主要类别） & nci & 零数据 & nci & 零数据 & 同类（K562／MCF7） \\
\midrule
""" + "\n".join(rows_nc) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "sections" / "V3_tab.tex").write_text(TAB)
print("图和表已更新")
