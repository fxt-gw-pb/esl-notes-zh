"""V2 记分牌（第二版）的图和表。运行：python3 code/V2_scoreboard_fig.py（几秒）；先运行 code/V2_scoreboard.R 生成 code/data/V2_*.csv。
输出 figures/sup/V2-saheart.pdf/.png、V2-prostate.pdf/.png，以及 sections/V2_tab.tex（两张记分牌表）。
  V2-saheart：(a) 各模型 AUC 与全变量 logistic 之差；(b) Brier 分数之差（都用 Nadeau–Bengio 修正区间）；
              (c) 校准曲线（第 1 次重复的样本外预测，lowess）。
  V2-prostate：(a) 各方法 MSE 与最小二乘之差；(b) 校准斜率（重复间的均值 ± 1 个标准差）。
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
OUT = HERE / "figures" / "sup"

SA_NAMES = {"logit": "logistic（全变量）", "nspline": "自然样条 logistic", "gam": "GAM", "tree": "分类树",
            "mars": "MARS", "rf": "随机森林", "boost": "boosting"}
PR_NAMES = {"ls": "最小二乘", "gam": "GAM", "tree": "回归树", "mars": "MARS", "rf": "随机森林", "boost": "boosting"}
COL = {"logit": sp.BLUE, "ls": sp.BLUE, "nspline": sp.SKY, "gam": sp.GREEN, "tree": sp.INK2, "mars": sp.PURPLE,
       "rf": sp.ORANGE, "boost": sp.VERMILLION}


def forest(ax, tab, keys, col, names, xlab, title, xlim=None):
    for i, k in enumerate(keys):
        d, lo, hi = tab.loc[k, col], tab.loc[k, col + "_lo"], tab.loc[k, col + "_hi"]
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=COL[k], ms=4, capsize=2, lw=1.1)
    ax.axvline(0, color=sp.CONTEXT, lw=0.8)
    ax.set_yticks(range(len(keys)), [names[k] for k in keys])
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlab)
    ax.set_title(title, fontsize=7.8)


# ---------------- SAheart ----------------
m = pd.read_csv(DATA / "V2_saheart_metrics.csv").set_index("model")
pred = pd.read_csv(DATA / "V2_saheart_pred.csv")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.05, 0.8, 1]})
order = [k for k in SA_NAMES if k != "logit"][::-1]
forest(a1, m, order, "dauc", SA_NAMES, "AUC 之差（95% 区间）", f"(a) AUC：与全变量 logistic 比（其 {m.loc['logit', 'auc']:.3f}）")
forest(a2, m, order, "dbrier", SA_NAMES, "Brier 之差（95% 区间）", f"(b) Brier（参照 {m.loc['logit', 'brier']:.3f}）")
a2.set_yticklabels([])
y = pred["chd"].to_numpy()
for k in ["logit", "gam", "mars", "rf", "boost"]:   # 树的预测只有几十个取值，lowess 曲线没有意义，只在表里报斜率
    sm = lowess(y, pred[k].to_numpy(), frac=0.6, return_sorted=True)
    a3.plot(sm[:, 0], sm[:, 1], color=COL[k], lw=1.3, label=f"{SA_NAMES[k]}：{m.loc[k, 'slope']:.2f}")
a3.plot([0, 1], [0, 1], color=sp.CONTEXT, lw=0.8, ls="--")
a3.set_xlim(0, 0.9)
a3.set_ylim(0, 0.9)
a3.set_xlabel("样本外预测概率")
a3.set_ylabel("实际患病比例（lowess）")
a3.set_title("(c) 校准（样本尺度）", fontsize=7.8)
a3.legend(fontsize=6.0, loc="upper left", title="校准斜率", title_fontsize=6.3)
fig.tight_layout()
sp.save(fig, OUT / "V2-saheart")

# ---------------- prostate ----------------
q = pd.read_csv(DATA / "V2_prostate_metrics.csv").set_index("model").loc[list(PR_NAMES)]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
order = [k for k in PR_NAMES if k != "ls"][::-1]
forest(b1, q, order, "dmse", PR_NAMES, "MSE 之差（95% 区间）", f"(a) 与最小二乘比（其 MSE = {q.loc['ls', 'mse']:.3f}）")
keys = list(PR_NAMES)
x = np.arange(len(keys))
b2.axhline(1, color=sp.CONTEXT, lw=0.8, ls="--")
for i, k in enumerate(keys):
    b2.errorbar(i, q.loc[k, "slope"], yerr=q.loc[k, "slope_sd"], fmt="o", color=COL[k], ms=4.5, capsize=2)
b2.set_xticks(x, [PR_NAMES[k].replace("最小二乘", "最小\n二乘").replace("随机森林", "随机\n森林") for k in keys], fontsize=7)
b2.set_ylabel("校准斜率")
b2.set_title("(b) 校准斜率（重复间均值 ± 1 个标准差）", fontsize=7.8)
fig.tight_layout()
sp.save(fig, OUT / "V2-prostate")

# ---------------- 表（写入 sections/V2_tab.tex，由本脚本生成，勿手改） ----------------
f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
num = lambda v: (f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}")
sgn = lambda v: (f"$+${v:.3f}" if v > 0.0005 else (f"$-${abs(v):.3f}" if v < -0.0005 else "0.000"))
diff = lambda d, lo, hi: f"{sgn(d)}（{num(lo)}，{num(hi)}）"
tune_sa = {"logit": "--", "nspline": "各 df = 4", "gam": "REML", "tree": "剪枝（CV）", "mars": "GCV 剪枝",
           "rf": "默认", "boost": "棵数（CV）"}
tune_pr = {"ls": "--", "gam": "REML", "tree": "剪枝（CV）", "mars": "GCV 剪枝", "rf": "默认", "boost": "棵数（CV）"}


def _fmt(x):
    x = float(x)
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 or x >= 100 else f"{x:.1f}"


def cx(v, unit=""):
    """R 端写的是“中位数（最小--最大）”，%.3g 会把 1900 写成 1.9e+03；这里统一重排：整数或 ≥100 取整，其余 1 位小数。"""
    if not isinstance(v, str) or not v.strip():
        return "--"
    nums = re.findall(r"[0-9.]+(?:e[+-]?[0-9]+)?", v)
    if len(nums) != 3:
        return v.replace("--", "–") + unit
    med, lo, hi = (_fmt(t) for t in nums)
    return f"{med}（{lo}–{hi}）{unit}"


fixed_sa = {"logit": "7", "nspline": "25"}   # 系数个数（不含截距）：7 个变量；6 个连续变量各 4 列样条基 + famhist
rows = []
for k in SA_NAMES:
    r = m.loc[k]
    d = "（参照）" if k == "logit" else diff(r.dauc, r.dauc_lo, r.dauc_hi)
    rows.append(f"{SA_NAMES[k]} & {tune_sa[k]} & {cx(r.cx) if k not in fixed_sa else fixed_sa[k]} & {f3(r.auc)} & {d} & {f3(r.sbrier)} & {f2(r.slope)} \\\\")
rows2 = []
for k in PR_NAMES:
    r = q.loc[k]
    d = "（参照）" if k == "ls" else diff(r.dmse, r.dmse_lo, r.dmse_hi)
    rows2.append(f"{PR_NAMES[k]} & {tune_pr[k]} & {cx(r.cx) if k != 'ls' else '8'} & {f3(r.mse)} & {d} & {f2(r.r2)} & {f2(r.slope)} \\\\")
TAB = r"""%% 由 code/V2_scoreboard_fig.py 生成，勿手改。
\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 C\quad SAheart（$N = 462$，冠心病 160 例；原书表 4.2 的 7 个变量）}
\begin{tabular}{@{}lllcccc@{}}
\toprule
模型 & 调参 & 复杂度 & AUC & 与 logistic 之差（95\% 区间） & 尺度化 Brier & 校准斜率 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption*{记分牌 D\quad prostate（$N = 97$，8 个预测变量）}
\begin{tabular}{@{}lllcccc@{}}
\toprule
方法 & 调参 & 复杂度 & MSE & 与最小二乘之差（95\% 区间） & $R^2$ & 校准斜率 \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "sections" / "V2_tab.tex").write_text(TAB)
print("图和表已更新")
