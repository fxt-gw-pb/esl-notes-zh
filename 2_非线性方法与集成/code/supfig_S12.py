"""S12（第 9 章）补充图。运行：python3 code/supfig_S12.py（任意目录均可，几秒）。
输出 figures/sup/S12-*.pdf/.png。数据由 code/S12_supfig_data.R 导出到 code/data/S12_*.csv；不纯度图是纯计算。"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
warnings.filterwarnings("ignore")

# ---------------- 1. 向后拟合（9.1.1 节，算法 9.1） ----------------
fa = pd.read_csv(DATA / "S12_backfit_age.csv")
conv = pd.read_csv(DATA / "S12_backfit_conv.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
cols = sp.ordinal(4)
for c, col in zip(["cycle1", "cycle2", "cycle3", "cycle25"], cols):
    lab = {"cycle1": "第 1 轮（= 单独对年龄平滑）", "cycle2": "第 2 轮", "cycle3": "第 3 轮", "cycle25": "第 25 轮（已收敛）"}[c]
    a1.plot(fa.age, fa[c], color=col, lw=1.5, label=lab)
a1.set_xlabel("年龄（岁）")
a1.set_ylabel("$\\hat f_{\\mathrm{age}}$（mmHg，已中心化）")
a1.set_title("sbp ~ f(age) + f(adiposity)：年龄项逐轮变化")
a1.legend(fontsize=7, loc="upper left")
names = {"age+alcohol": "age 与 alcohol", "age+adiposity": "age 与 adiposity", "obesity+adiposity": "obesity 与 adiposity"}
for (pair, g), col in zip(conv.groupby("pair", sort=False), [sp.GREEN, sp.BLUE, sp.VERMILLION]):
    a2.plot(g.cycle, np.log10(g.change), "o-", ms=2.5, lw=1.1, color=col,
            label=f"{names[pair]}（相关系数 {g.rho.iloc[0]:.2f}）")
a2.set_xlim(0.5, 20.5)
a2.set_ylim(-8, 1.5)
a2.set_xlabel("向后拟合的轮次")
a2.set_ylabel("log$_{10}$（相邻两轮拟合值的变化）")
a2.set_title("两个预测变量越相关，收敛越慢")
a2.legend(fontsize=7, loc="upper right")
fig.tight_layout()
sp.save(fig, OUT / "S12-backfit")

# ---------------- 2. 不纯度的凹性（9.2.3 节） ----------------
p = np.linspace(1e-6, 1 - 1e-6, 501)
mis = np.minimum(p, 1 - p)
gini = 2 * p * (1 - p)
ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / (2 * np.log(2))   # 与图 9.3 同样缩放，过 (0.5, 0.5)
Q = {"误分类率": lambda q: np.minimum(q, 1 - q), "Gini 指数": lambda q: 2 * q * (1 - q),
     "交叉熵（缩放）": lambda q: -(q * np.log(q) + (1 - q) * np.log(1 - q)) / (2 * np.log(2)) if 0 < q < 1 else 0.0}
qcol = {"误分类率": sp.GREEN, "Gini 指数": sp.BLUE, "交叉熵（缩放）": sp.ORANGE}


def split_value(f, kids):
    """kids = [(结点内类 1 比例, 该子结点占父结点的比例)]，返回加权平均不纯度。"""
    return sum(w * f(q) for q, w in kids)


fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax in (b1, b2):
    ax.plot(p, mis, color=qcol["误分类率"], lw=1.3, label="误分类率")
    ax.plot(p, gini, color=qcol["Gini 指数"], lw=1.3, label="Gini 指数")
    ax.plot(p, ent, color=qcol["交叉熵（缩放）"], lw=1.3, label="交叉熵（缩放）")
    ax.set_xlabel("结点内类 1 的比例 $p$")
# 左：原书 (400, 400) 例
A = [(0.75, 0.5), (0.25, 0.5)]           # (300,100) 与 (100,300)
B = [(200 / 600, 0.75), (1.0, 0.25)]     # (200,400) 与 (200,0)
print("（400, 400）例：")
for nm, f in Q.items():
    print(f"  {nm}：父结点 {f(0.5):.3f}；切分 A 后 {split_value(f, A):.3f}；切分 B 后 {split_value(f, B):.3f}")
for kids, ls, nmk in [(A, "--", "A"), (B, ":", "B")]:
    for nm in ["误分类率", "Gini 指数"]:
        f = Q[nm]
        xs = [q for q, _ in kids]
        b1.plot(xs, [f(q) for q in xs], ls=ls, color=qcol[nm], lw=1.0)
        b1.plot(xs, [f(q) for q in xs], "o", color=qcol[nm], ms=3)
        b1.plot(0.5, split_value(f, kids), "s", color=qcol[nm], ms=4, mfc="white")
b1.text(0.5, 0.015, "$p$ = 0.5 处的方块是切分后的加权平均：\n切分 A：Gini 0.375，误分类率 0.25\n切分 B：Gini 0.333，误分类率 0.25",
        fontsize=6.6, color=sp.INK2, ha="center", va="bottom")
b1.set_title("原书 (400, 400) 例：虚线为切分 A，点线为切分 B")
b1.set_ylim(0, 0.56)
b1.legend(fontsize=7, loc="upper left")
# 右：低患病率，父结点 p = 0.15，切成等大的 0.05 与 0.25
C = [(0.05, 0.5), (0.25, 0.5)]
print("低患病率例（父结点 p = 0.15，两个等大子结点 p = 0.05、0.25）：")
for nm, f in Q.items():
    print(f"  {nm}：父结点 {f(0.15):.4f}；切分后 {split_value(f, C):.4f}；下降 {f(0.15) - split_value(f, C):.4f}")
for nm in Q:
    f = Q[nm]
    b2.plot([0.05, 0.25], [f(0.05), f(0.25)], "--", color=qcol[nm], lw=1.0)
    b2.plot([0.05, 0.25], [f(0.05), f(0.25)], "o", color=qcol[nm], ms=3)
    b2.plot(0.15, split_value(f, C), "s", color=qcol[nm], ms=4, mfc="white")
    b2.plot(0.15, f(0.15), "^", color=qcol[nm], ms=4)
b2.axvline(0.15, color=sp.CONTEXT, lw=0.6, ls=":")
b2.set_xlim(0, 0.5)
b2.set_ylim(0, 0.52)
b2.set_title("患病率 15%：两个子结点都判为“未患病”")
b2.text(0.27, 0.05, "误分类率：子结点平均 = 父结点，\n这次切分“没有用”\nGini、交叉熵：平均值低于父结点\n（三角为父结点，空心方块为子结点平均）",
        fontsize=6.8, color=sp.INK2, va="bottom")
fig.tight_layout()
sp.save(fig, OUT / "S12-impurity")

# ---------------- 3. 树的不稳定与不光滑（9.2.4 节） ----------------
tr = pd.read_csv(DATA / "S12_bone_tree.csv")
ss = pd.read_csv(DATA / "S12_bone_ss.csv")
bm = pd.read_csv(DATA / "S12_bone_male.csv")
bcols = [c for c in tr.columns if c.startswith("b")]
fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True)
for ax, d, nm in [(c1, tr, "回归树（8 个终端结点）"), (c2, ss, "平滑样条（df = 8）")]:
    ax.plot(bm.age, bm.spnbmd, ".", color=sp.CONTEXT, ms=2, alpha=0.6)
    for c in bcols:
        ax.plot(d.age, d[c], color=sp.SKY, lw=0.5, alpha=0.7, drawstyle="steps-post" if d is tr else "default")
    ax.plot(d.age, d["orig"], color=sp.BLUE, lw=1.5, drawstyle="steps-post" if d is tr else "default")
    ax.set_title(nm)
    ax.set_xlabel("年龄（岁）")
    ax.set_ylim(-0.06, 0.2)
c1.set_ylabel("骨密度相对变化")
sdt = tr[bcols].std(axis=1)
sds = ss[bcols].std(axis=1)
print(f"骨密度：逐点标准差平均 树 {sdt.mean():.4f}，平滑样条 {sds.mean():.4f}")
c3.plot(tr.age, sdt, color=sp.VERMILLION, lw=1.3, label="回归树")
c3.plot(ss.age, sds, color=sp.BLUE, lw=1.3, label="平滑样条")
c3.set_title("30 个自助样本上拟合值的标准差")
c3.set_xlabel("年龄（岁）")
c3.legend(fontsize=7)
fig.tight_layout()
sp.save(fig, OUT / "S12-tree-instability")

# ---------------- 4. 代价复杂度剪枝（9.2.2 节） ----------------
pr = pd.read_csv(DATA / "S12_saheart_prune.csv")
amax = 0.06
al = np.linspace(0, amax, 601)
fig, (d1, d2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
lines = np.array([e + al * L for e, L in zip(pr.train_err, pr.leaves)])
env = lines.min(axis=0)
best = lines.argmin(axis=0)
for k, (e, L) in enumerate(zip(pr.train_err, pr.leaves)):
    d1.plot(al, e + al * L, color=sp.LIGHT if L > 1 else sp.CONTEXT, lw=0.8)
d1.plot(al, env, color=sp.BLUE, lw=2.0, label="下包络 = 各 $\\alpha$ 下的最优子树 $T_\\alpha$")
seen = []
for i in range(len(al)):
    if best[i] not in seen:
        seen.append(best[i])
        L = int(pr.leaves.iloc[best[i]])
        d1.plot(al[i], env[i], "o", color=sp.VERMILLION, ms=3)
        if L in (1, 2, 3, 6, 22):
            d1.annotate(f"|T| = {L}", xy=(al[i], env[i]), xytext=(3, -10) if L != 22 else (4, -2),
                        textcoords="offset points", fontsize=6.5, color=sp.INK2)
print("下包络上依次出现的子树（终端结点数）：", [int(pr.leaves.iloc[b]) for b in seen])
d1.set_xlim(0, amax)
d1.set_ylim(0.15, 0.5)
d1.set_xlabel("复杂度参数 $\\alpha$（按每个观测计）")
d1.set_ylabel("$C_\\alpha(T)/N$ = 训练误分类率 + $\\alpha|T|$")
d1.set_title("每棵子树是一条直线，斜率为 |T|")
d1.legend(fontsize=7, loc="upper left")
d2.plot(pr.leaves, pr.train_err, "o-", color=sp.INK2, ms=3, lw=1.0, label="训练误分类率")
d2.errorbar(pr.leaves, pr.cv_err, yerr=pr.cv_se, fmt="o-", color=sp.VERMILLION, ms=3, lw=1.0, capsize=2,
            label="10 折交叉验证误差 ± 1 SE")
i = pr.cv_err.idxmin()
d2.axhline(pr.cv_err[i] + pr.cv_se[i], color=sp.CONTEXT, lw=0.6, ls=":")
d2.set_xlabel("终端结点数 |T|")
d2.set_ylabel("误分类率")
d2.set_title("南非心脏病：选哪棵子树")
d2.text(7, 0.43, "1-SE 规则选 3 个终端结点：\nage < 50.5：患病 22%\nage ≥ 50.5、无家族史：40%\nage ≥ 50.5、有家族史：70%",
        fontsize=6.8, color=sp.INK2, va="top")
d2.legend(fontsize=7, loc="lower left")
d2.set_ylim(0.1, 0.45)
fig.tight_layout()
sp.save(fig, OUT / "S12-prune")
