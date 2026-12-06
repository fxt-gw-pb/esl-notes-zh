"""C09（CASI 第 17 章配套译读）补充图。运行：python3 code/supfig_C09.py（任意目录均可，几秒）。
输出 figures/sup/C09-rfse.pdf/.png：随机森林预测值的刀切法与无穷小刀切法标准误。
数据 code/data/C09_se_B.csv、C09_se_spread.csv、C09_saheart.csv，由 code/C09_rf_se.R 生成（说明见该脚本开头）。"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
CJ, CIJ = "#D55E00", "#0072B2"          # 刀切法、无穷小刀切法


def rfse():
    byB = pd.read_csv(DATA / "C09_se_B.csv")
    sa = pd.read_csv(DATA / "C09_saheart.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))

    # (a) 估计方差 / 真方差 随 B
    a = ax[0]
    style = {"J": (CJ, "--", "刀切法 (17.4)"), "J_U": (CJ, "-", "刀切法，校正 (17.5)"),
             "IJ": (CIJ, "--", "无穷小刀切法 (17.19)"), "IJ_U": (CIJ, "-", "无穷小刀切法，校正 (17.21)")}
    for k, (c, ls, lab) in style.items():
        s = byB[(byB.est == k) & (byB.ratio_med > 0)]          # 中位数为负（B 很小时的 IJ_U）或无定义的不画
        a.plot(s.B, s.ratio_med, ls=ls, color=c, marker="o", ms=2.5, lw=1.1, label=lab)
    a.axhline(1, color="0.4", lw=0.7, ls=":")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xticks([25, 100, 500, 2000]); a.set_xticklabels(["25", "100", "500", "2000"]); a.minorticks_off()
    a.set_yticks([0.3, 1, 3, 10, 30, 100]); a.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    a.set_xlabel("树的数量 $B$"); a.set_ylabel("估计的方差 / 真方差")
    a.set_title("(a) 有限 $B$ 的蒙特卡罗偏倚", loc="left")

    # (b) 单个训练集上的标准误 / 真标准误：箱线（5%、25%、50%、75%、95% 分位）
    b = ax[1]
    sp_ = pd.read_csv(DATA / "C09_se_spread.csv")
    Bs = sorted(sp_.B.unique())
    for k, c, dx, lab in (("J_U", CJ, -0.18, "刀切法，校正"), ("IJ_U", CIJ, 0.18, "无穷小刀切法，校正")):
        for i, Bv in enumerate(Bs):
            r = sp_[(sp_.B == Bv) & (sp_.est == k)].iloc[0]
            x = i + dx
            b.plot([x, x], [r.q05, r.q95], color=c, lw=0.8)
            b.add_patch(plt.Rectangle((x - 0.13, r.q25), 0.26, r.q75 - r.q25, facecolor="white", edgecolor=c, lw=0.9))
            b.plot([x - 0.13, x + 0.13], [r.q50, r.q50], color=c, lw=1.4)
    b.axhline(1, color="0.4", lw=0.7, ls=":")
    b.set_xticks(range(len(Bs))); b.set_xticklabels([str(v) for v in Bs]); b.set_xlim(-0.6, len(Bs) - 0.4)
    b.set_ylim(0, None)
    b.set_xlabel("树的数量 $B$"); b.set_ylabel("单个训练集上的标准误 / 真标准误")
    b.set_title("(b) 校正后的估计有多稳定", loc="left")

    # (c) 南非心脏病数据：预测概率与标准误
    c = ax[2]
    ok, miss = sa[sa.miss == 0], sa[sa.miss == 1]
    c.scatter(ok.prob, ok.se_IJ_U, s=9, facecolors="none", edgecolors="0.45", lw=0.6, label="分类正确")
    c.scatter(miss.prob, miss.se_IJ_U, s=9, color="#E69F00", lw=0, label="误分类")
    c.axvline(0.5, color="0.6", lw=0.7, ls=":")
    c.set_xlim(-0.02, 1.02); c.set_ylim(0, None)
    c.set_xlabel("预测的冠心病概率"); c.set_ylabel("标准误（无穷小刀切法，校正）")
    c.set_title("(c) 南非心脏病数据的测试集", loc="left")
    c.legend(frameon=False, fontsize=6.5, loc="lower right")

    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, frameon=False, fontsize=7,
               handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.91))
    sp.save(fig, OUT / "C09-rfse")


if __name__ == "__main__":
    rfse()
