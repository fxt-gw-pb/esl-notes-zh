"""V1 记分牌（第一版）的图和表。运行：python3 code/V1_scoreboard_fig.py（几秒）；先运行 code/V1_scoreboard.R 生成 code/data/V1_*.csv。
输出 figures/sup/V1-saheart.pdf/.png、V1-prostate.pdf/.png，以及 sections/V1_tab.tex（两张记分牌表）。
  V1-saheart：(a) 各模型 AUC 与全变量 logistic 之差（Nadeau–Bengio 修正区间）；(b) 校准曲线（第 1 次重复的样本外预测，lowess）；
              (c) 换算到人群患病率 5.1% 后的决策曲线。
  V1-prostate：(a) 各方法 MSE 与最小二乘之差（按交叉验证误差最小调参）；(b) 两种调参规则下的校准斜率。
"""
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
OUT = HERE / "figures" / "sup"

SA_NAMES = {"logit_full": "logistic（全变量）", "logit_step": "logistic（AIC 向后删除）", "lda": "LDA",
            "ridge": "岭 logistic", "lasso": "lasso logistic"}
SA_COL = {"logit_full": sp.BLUE, "logit_step": sp.SKY, "lda": sp.GREEN, "ridge": sp.ORANGE, "lasso": sp.VERMILLION}
PR_NAMES = {"ls": "最小二乘", "subset": "最优子集", "ridge": "岭回归", "lasso": "lasso", "pcr": "主成分回归", "pls": "偏最小二乘"}

# ---------------- SAheart ----------------
m = pd.read_csv(DATA / "V1_saheart_metrics.csv").set_index("model")
pred = pd.read_csv(DATA / "V1_saheart_pred.csv")
nb = pd.read_csv(DATA / "V1_saheart_nb.csv")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.05, 1, 1]})
order = [k for k in SA_NAMES if k != "logit_full"][::-1]
for i, k in enumerate(order):
    d, lo, hi = m.loc[k, "dauc"], m.loc[k, "dauc_lo"], m.loc[k, "dauc_hi"]
    a1.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=SA_COL[k], ms=4, capsize=2, lw=1.1)
a1.axvline(0, color=sp.CONTEXT, lw=0.8)
a1.set_yticks(range(len(order)), [SA_NAMES[k] for k in order])
a1.set_xlim(-0.02, 0.02)
a1.set_xlabel("AUC 之差（95% 区间）")
a1.set_title(f"(a) 与全变量 logistic 比（其 AUC = {m.loc['logit_full', 'auc']:.3f}）", fontsize=7.6)
y = pred["chd"].to_numpy()
cal = [("logit_full", "全变量 logistic", sp.BLUE, "-"), ("ridge", "岭（误差最小）", sp.ORANGE, "-"),
       ("ridge_1se", "岭（一倍标准误）", sp.ORANGE, ":")]
for k, lab, col, ls in cal:
    sm = lowess(y, pred[k].to_numpy(), frac=0.6, return_sorted=True)
    a2.plot(sm[:, 0], sm[:, 1], color=col, lw=1.4, ls=ls, label=f"{lab}：{m.loc[k, 'slope']:.2f}")
a2.plot([0, 1], [0, 1], color=sp.CONTEXT, lw=0.8, ls="--")
a2.set_xlim(0, 0.9)
a2.set_ylim(0, 0.9)
a2.set_xlabel("样本外预测概率")
a2.set_ylabel("实际患病比例（lowess）")
a2.set_title("(b) 校准（样本尺度）")
a2.legend(fontsize=6.2, loc="upper left", title="校准斜率", title_fontsize=6.4)
for k in SA_NAMES:
    a3.plot(nb.threshold, nb[k], color=SA_COL[k], lw=1.1)
a3.plot(nb.threshold, nb.treat_all, color=sp.INK2, lw=1.0, ls="--", label="全部干预")
a3.axhline(0, color=sp.CONTEXT, lw=0.8, label="全不干预")
a3.set_xlim(0.01, 0.20)
a3.set_ylim(-0.01, 0.045)
a3.set_xlabel("阈值概率（人群尺度）")
a3.set_ylabel("净获益")
a3.set_title("(c) 决策曲线（人群患病率 5.1%）", fontsize=8)
a3.legend(fontsize=6.3, loc="upper right")
fig.tight_layout()
sp.save(fig, OUT / "V1-saheart")

# ---------------- prostate ----------------
q = pd.read_csv(DATA / "V1_prostate_metrics.csv").set_index("model").loc[list(PR_NAMES)]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
order = [k for k in PR_NAMES if k != "ls"][::-1]
for i, k in enumerate(order):
    d, lo, hi = q.loc[k, "dmse"], q.loc[k, "dmse_lo"], q.loc[k, "dmse_hi"]
    b1.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=sp.BLUE, ms=4, capsize=2, lw=1.1)
b1.axvline(0, color=sp.CONTEXT, lw=0.8)
b1.set_yticks(range(len(order)), [PR_NAMES[k] for k in order])
b1.set_xlim(-0.06, 0.10)
b1.set_xlabel("MSE 之差（95% 区间）")
b1.set_title(f"(a) 与最小二乘比（其 MSE = {q.loc['ls', 'mse']:.3f}）", fontsize=7.8)
tuned = [k for k in PR_NAMES if k != "ls"]
x = np.arange(len(tuned))
b2.axhline(1, color=sp.CONTEXT, lw=0.8, ls="--")
b2.plot(x - 0.1, q.loc[tuned, "slope"], "o", color=sp.BLUE, ms=4.5, label="交叉验证误差最小")
b2.plot(x + 0.1, q.loc[tuned, "slope_1se"], "s", color=sp.VERMILLION, ms=4.5, label="一倍标准误规则")
b2.set_xticks(x, ["最优\n子集", "岭回归", "lasso", "主成分\n回归", "偏最小\n二乘"], fontsize=7)
b2.set_ylim(0.8, 1.45)
b2.set_ylabel("校准斜率")
b2.set_title("(b) 两种调参规则")
b2.legend(fontsize=6.8, loc="upper left")
fig.tight_layout()
sp.save(fig, OUT / "V1-prostate")

# ---------------- 表（写入 sections/V1_tab.tex，由本脚本生成，勿手改） ----------------
f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
num = lambda v: (f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}")
sgn = lambda v: (f"$+${v:.3f}" if v > 0.0005 else (f"$-${abs(v):.3f}" if v < -0.0005 else "0.000"))
diff = lambda d, lo, hi: f"{sgn(d)}（{num(lo)}，{num(hi)}）"
tune_sa = {"logit_full": "--", "logit_step": "AIC", "lda": "--", "ridge": "误差最小", "lasso": "误差最小",
           "ridge_1se": "一倍标准误", "lasso_1se": "一倍标准误"}
name_sa = dict(SA_NAMES, ridge_1se="岭 logistic", lasso_1se="lasso logistic")
rows = []
for k in list(SA_NAMES) + ["ridge_1se", "lasso_1se"]:
    r = m.loc[k]
    d = "（参照）" if k == "logit_full" else diff(r.dauc, r.dauc_lo, r.dauc_hi)
    if k == "ridge_1se":
        rows.append(r"\midrule")
    rows.append(f"{name_sa[k]} & {tune_sa[k]} & {f3(r.auc)} & {d} & {f3(r.sbrier)} & {f2(r.slope)} \\\\")
rows2 = []
for k in PR_NAMES:
    r = q.loc[k]
    cx = "8" if k == "ls" else ("--" if k == "ridge" else f"{r.cx} / {r.cx_1se}")
    d = "（参照）" if k == "ls" else diff(r.dmse, r.dmse_lo, r.dmse_hi)
    rows2.append(f"{PR_NAMES[k]} & {cx} & {f3(r.mse)} & {d} & {f2(r.r2)} & {f2(r.slope)} & {f3(r.mse_1se)} & {f2(r.slope_1se)} \\\\")
TAB = r"""%% 由 code/V1_scoreboard_fig.py 生成，勿手改。
\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption*{记分牌 A\quad SAheart（$N = 462$，冠心病 160 例；原书表 4.2 的 7 个变量）}
\begin{tabular}{@{}llcccc@{}}
\toprule
模型 & 调参 & AUC & 与全变量 logistic 之差（95\% 区间） & 尺度化 Brier & 校准斜率 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption*{记分牌 B\quad prostate（$N = 97$，8 个预测变量）}
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{4}{c}{交叉验证误差最小} & \multicolumn{2}{c}{一倍标准误规则} \\
\cmidrule(lr){3-6}\cmidrule(l){7-8}
方法 & 复杂度 & MSE & 与最小二乘之差（95\% 区间） & $R^2$ & 校准斜率 & MSE & 校准斜率 \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "sections" / "V1_tab.tex").write_text(TAB)
print("图和表已更新")
