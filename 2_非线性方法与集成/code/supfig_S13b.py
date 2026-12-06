"""S13b（第 16 章）补充图。运行：python3 code/supfig_S13b.py [图名 ...]（任意目录均可，约 30 秒）。
输出 figures/sup/S13b-*.pdf/.png。
  S13b-stumps   16.2.1 节：前列腺数据的全部树桩构成字典，lasso、向前分步（算法 16.1）与不收缩的贪心 boosting，在本脚本里现算
                数据：卷一 code/data/S03_prostate_std.csv（标准化后的 8 个预测变量、lpsa、train 标记；树桩对单调变换不变）
  S13b-isle     16.3.1 节：spam 数据上 ISLE 的 lasso 后处理    数据 code/data/S13b_isle_*.csv
  S13b-rulefit  16.3.2 节：南非心脏病数据上的规则集成          数据 code/data/S13b_rulefit_*.csv
后两张的数据分别由 code/S13b_isle.R、code/S13b_rulefit.R 生成（说明见各脚本开头）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"


# ---------------------------------------------------------------- S13b-stumps
def stump_basis(Xtr, Xte, names):
    cols_tr, cols_te, var = [], [], []
    for j, nm in enumerate(names):
        u = np.unique(Xtr[:, j])
        for c in (u[:-1] + u[1:]) / 2:                      # 相邻取值的中点：每个切点给出一个不同的划分
            cols_tr.append(Xtr[:, j] > c)
            cols_te.append(Xte[:, j] > c)
            var.append(nm)
    return np.column_stack(cols_tr).astype(float), np.column_stack(cols_te).astype(float), np.array(var)


def stumps():
    d = pd.read_csv(HERE.parent / "1_基础与线性方法" / "code" / "data" / "S03_prostate_std.csv")
    names = ["lcavol", "lweight", "age", "lbph", "svi", "lcp", "gleason", "pgg45"]
    tr = d.train.astype(str).str.upper().str.startswith("T")
    Btr, Bte, var = stump_basis(d.loc[tr, names].to_numpy(), d.loc[~tr, names].to_numpy(), names)
    mu, sd = Btr.mean(0), Btr.std(0)
    Btr, Bte = (Btr - mu) / sd, (Bte - mu) / sd                  # 每个树桩标准化（均值 0、方差 1）
    ytr, yte = d.lpsa[tr].to_numpy(), d.lpsa[~tr].to_numpy()
    y0 = ytr.mean()
    yc = ytr - y0
    N, K = Btr.shape
    # lasso 的精确路径（坐标下降）
    alphas, coefs, _ = lasso_path(Btr, yc, n_alphas=300, eps=1e-4, max_iter=200000)
    las = dict(l1=np.abs(coefs).sum(0), tr=((yc[:, None] - Btr @ coefs) ** 2).mean(0),
               te=((yte[:, None] - y0 - Bte @ coefs) ** 2).mean(0), coefs=coefs)
    L1max = las["l1"].max()

    def stagewise(step, eps=None, nmax=40000, every=1):
        a = np.zeros(K)
        r = yc.copy()
        out = []
        for m in range(nmax):
            g = Btr.T @ r / N                                   # 各树桩与当前残差的内积
            k = np.argmax(np.abs(g))
            delta = eps * np.sign(g[k]) if step == "eps" else g[k]   # 算法 16.1 走 eps；贪心一步走到最小二乘
            a[k] += delta
            r -= delta * Btr[:, k]
            if m % every == 0:
                out.append((np.abs(a).sum(), (r ** 2).mean(), ((yte - y0 - Bte @ a) ** 2).mean(), a.copy()))
            if np.abs(a).sum() > 1.6 * L1max:
                break
        return dict(l1=np.array([o[0] for o in out]), tr=np.array([o[1] for o in out]),
                    te=np.array([o[2] for o in out]), coefs=np.column_stack([o[3] for o in out]))

    fs = stagewise("eps", eps=0.002, every=20)
    gr = stagewise("full", nmax=3000)
    show = ["lcavol", "lweight", "svi", "lbph", "pgg45"]
    cols = dict(zip(show, [sp.BLUE, sp.VERMILLION, sp.GREEN, sp.ORANGE, sp.PURPLE]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for v in show:
        idx = var == v
        a1.plot(las["l1"], np.abs(las["coefs"][idx]).sum(0), color=cols[v], lw=1.4, label=v)
        a1.plot(fs["l1"], np.abs(fs["coefs"][idx]).sum(0), color=cols[v], lw=1.0, ls=(0, (2, 1.5)))
    a1.plot([], [], color=sp.INK2, lw=1.4, label="lasso（实线）")
    a1.plot([], [], color=sp.INK2, lw=1.0, ls=(0, (2, 1.5)), label="向前分步 $\\varepsilon$ = 0.002（虚线）")
    a1.set_xlim(0, L1max)
    a1.set_xlabel("全部树桩系数的 $L_1$ 范数 $\\sum_k |\\alpha_k|$")
    a1.set_ylabel("该变量名下树桩系数的 $\\sum |\\alpha_k|$")
    a1.set_title(f"(a) {K} 个树桩的字典：前半段几乎重合，后半段分开", fontsize=8)
    a1.legend(fontsize=6.2, loc="upper left", ncol=1)
    for P, c, lab, ls in [(las, sp.BLUE, "lasso", "-"), (fs, sp.GREEN, "向前分步 $\\varepsilon$ = 0.002", (0, (2, 1.5))),
                          (gr, sp.VERMILLION, "贪心 boosting（$\\nu$ = 1）", "-")]:
        a2.plot(P["l1"], P["te"], color=c, lw=1.3, ls=ls, label=lab)
        i = np.argmin(P["te"])
        a2.plot(P["l1"][i], P["te"][i], "o", color=c, ms=3.5)
    a2.axhline(0.479, color=sp.INK2, lw=0.8, ls=":", label="线性 lasso（表 3.3）")
    a2.set_xlim(0, 12)
    a2.set_ylim(0.3, 1.3)
    a2.set_xlabel("$\\sum_k |\\alpha_k|$")
    a2.set_ylabel("测试集均方误差（30 例）")
    a2.set_title("(b) 测试误差", fontsize=8)
    a2.legend(fontsize=6.2, loc="upper right")
    fig.tight_layout()
    sp.save(fig, OUT / "S13b-stumps")
    for nm, P in [("lasso", las), ("FS", fs), ("greedy", gr)]:
        i = np.argmin(P["te"])
        nz = int((np.abs(P["coefs"][:, i]) > 1e-10).sum())
        print(f"S13b-stumps {nm}: 最低测试 MSE {P['te'][i]:.3f}（L1 = {P['l1'][i]:.2f}，非零树桩 {nz}）")
    print(f"S13b-stumps：字典 {K} 个树桩（{pd.Series(var).value_counts().to_dict()}）；lasso 最大 L1 {L1max:.2f}")
    # 两条路径的差距：在同一 L1 处比较训练 MSE
    grid = np.linspace(0.05, 0.95, 19) * L1max
    nonmono = sum(int(np.any(np.diff(np.abs(las["coefs"][k])) < -1e-3)) for k in range(K))
    print(f"S13b-stumps：lasso 路径上绝对值曾经下降的树桩系数 {nonmono} 个")
    nonmono_fs = sum(int(np.any(np.diff(np.abs(fs["coefs"][k])) < -1e-3)) for k in range(K))
    print(f"S13b-stumps：向前分步路径上绝对值曾经下降（超过 0.001）的树桩系数 {nonmono_fs} 个；变号的 {sum(int(np.any(fs['coefs'][k] > 1e-9) and np.any(fs['coefs'][k] < -1e-9)) for k in range(K))} 个")
    dtr = np.interp(grid, fs["l1"], fs["tr"]) - np.interp(grid, las["l1"], las["tr"])
    print(f"S13b-stumps：同一 L1 处向前分步比 lasso 多出的训练 MSE：最大 {dtr.max():.4f}，平均 {dtr.mean():.4f}")
    j = np.argmin(gr["te"])
    print(f"S13b-stumps 贪心：第 1 步 L1 = {gr['l1'][0]:.2f}；最低测试 MSE 出现在第 {j + 1} 步")


# ---------------------------------------------------------------- S13b-isle
def isle():
    gb = pd.read_csv(DATA / "S13b_isle_gbm.csv")
    path = pd.read_csv(DATA / "S13b_isle_path.csv")
    w = pd.read_csv(DATA / "S13b_isle_w.csv")
    cvbest = path.cvdev.idxmin()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    a1.plot(gb.m, gb.gbm_err, color=sp.INK2, lw=1.0, label="梯度 boosting：前 $m$ 棵树")
    pp = path[path.nz > 0]
    a1.plot(pp.nz, pp.test_err, color=sp.VERMILLION, lw=1.2, label="lasso 后处理：非零的树数")
    a1.plot(path.nz[cvbest], path.test_err[cvbest], "o", color=sp.VERMILLION, ms=4)
    a1.annotate(f"交叉验证选的 $\\lambda$\n{path.nz[cvbest]} 棵，{path.test_err[cvbest]:.3f}",
                (path.nz[cvbest], path.test_err[cvbest]), xytext=(330, 0.060), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6))
    i = gb.gbm_err.idxmin()
    a1.plot(gb.m[i], gb.gbm_err[i], "o", color=sp.INK2, ms=4)
    a1.annotate(f"最低：{gb.m[i]} 棵，{gb.gbm_err[i]:.3f}", (gb.m[i], gb.gbm_err[i]), xytext=(1100, 0.038),
                fontsize=6.5, arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6))
    a1.set_xlim(0, 2500)
    a1.set_ylim(0.035, 0.07)
    a1.set_xlabel("树的棵数")
    a1.set_ylabel("测试误分类率（1536 封）")
    a1.set_title("(a) 与图 16.7 同样的设定", fontsize=8)
    a1.legend(fontsize=6.3, loc="upper right")
    wm = w[w.w_min != 0]
    a2.plot(w.m, w.m, color=sp.INK2, lw=1.0, label="梯度 boosting（每棵树权重 1）")
    a2.plot(w.m, w.w_min.cumsum(), color=sp.BLUE, lw=1.3, label="lasso 后处理，lambda.min")
    a2.plot(w.m, w.w_1se.cumsum(), color=sp.BLUE, lw=1.0, ls=(0, (2, 1.5)), label="lasso 后处理，lambda.1se")
    a2.plot(wm.m, np.full(len(wm), -60), "|", color=sp.BLUE, ms=4, mew=0.5)
    a2.axvline(gb.m[i], color=sp.INK2, lw=0.6, ls=":")
    a2.text(gb.m[i] + 30, 600, f"boosting 测试\n误差最低处\n（{gb.m[i]} 棵）", fontsize=6.2, color=sp.INK2, va="top")
    a2.set_xlim(0, 2500)
    a2.set_ylim(-120, 2500)
    a2.set_xlabel("树的序号 $m$（底部短线：后处理保留的树）")
    a2.set_ylabel("前 $m$ 棵树的权重之和")
    a2.set_title(f"(b) 权重的重新分配（lambda.min 保留 {len(wm)} 棵）", fontsize=8)
    a2.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout()
    sp.save(fig, OUT / "S13b-isle")
    cs, cs1 = w.w_min.cumsum(), w.w_1se.cumsum()
    for m in (100, 200, 500, 808, 1000, 2500):
        print(f"S13b-isle：前 {m} 棵的权重之和 lambda.min {cs[m - 1]:.0f}，1se {cs1[m - 1]:.0f}")
    print(f"S13b-isle：权重 > 1 的 {int((w.w_min > 1).sum())} / {len(wm)}")


# ---------------------------------------------------------------- S13b-rulefit
def _rule_label(desc):
    import re
    parts = []
    for c in desc.split(" & "):
        m = re.match(r'(\w+) %in% c\("(\w+)"\)', c.strip())
        if m:
            parts.append(f"家族史{'有' if m.group(2) == 'Present' else '无'}")
        else:
            v, op, x = c.strip().split()
            parts.append(f"{v} {'≤' if op == '<=' else '>'} {float(x):g}")
    return " 且 ".join(parts)


def _rule_support(desc, sa):
    import re
    ok = np.ones(len(sa), bool)
    for c in desc.split(" & "):
        m = re.match(r'(\w+) %in% c\("(\w+)"\)', c.strip())
        if m:
            ok &= (sa[m.group(1)] == m.group(2)).to_numpy()
        else:
            v, op, x = c.strip().split()
            ok &= (sa[v] <= float(x)).to_numpy() if op == "<=" else (sa[v] > float(x)).to_numpy()
    return ok.mean()


def rulefit():
    terms = pd.read_csv(DATA / "S13b_rulefit_terms.csv").sort_values("imp")
    cv = pd.read_csv(DATA / "S13b_rulefit_cv.csv")
    sa = pd.read_csv(HERE.parent / "1_基础与线性方法" / "code" / "data" / "S05_SAheart.csv")
    terms["label"] = [_rule_label(d) if r.startswith("rule") else d for r, d in zip(terms.rule, terms.desc)]
    terms["sup"] = [_rule_support(d, sa) if r.startswith("rule") else np.nan for r, d in zip(terms.rule, terms.desc)]
    fig = plt.figure(figsize=(7.4, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.3, 1.1, 1.1], wspace=0.5)
    a1 = fig.add_subplot(gs[0])
    y = np.arange(len(terms))
    col = [sp.VERMILLION if c > 0 else sp.BLUE for c in terms.coef]
    a1.barh(y, terms.imp, color=col, height=0.65)
    a1.set_yticks(y)
    a1.set_yticklabels([f"{l}（{100 * s:.0f}%）" for l, s in zip(terms.label, terms.sup)], fontsize=6.0)
    a1.set_xlabel("重要性 $|\\hat a_k| \\cdot \\mathrm{SD}(r_k)$")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=sp.VERMILLION, label="系数 > 0（风险升高）"), Patch(color=sp.BLUE, label="系数 < 0（风险降低）")],
              fontsize=6.2, loc="lower right")
    a1.set_xlim(0, terms.imp.max() * 1.08)
    nlin = int((~terms.rule.str.startswith("rule")).sum())
    a1.set_title(f"(a) 全部 462 例：lambda.1se 留下 {len(terms) - nlin} 条规则、{nlin} 个线性项\n括号内为满足规则的患者比例", fontsize=7.5)
    order = ["logistic", "rules", "rules+linear"]
    names = ["logistic\n主效应", "只用\n规则", "规则 +\n线性项"]
    cols = [sp.INK2, sp.ORANGE, sp.GREEN]
    for k, (var, lab) in enumerate([("dev", "平均偏差（越小越好）"), ("auc", "AUC（越大越好）")]):
        ax = fig.add_subplot(gs[k + 1])
        for j, m in enumerate(order):
            v = cv.loc[cv.model == m, var].to_numpy()
            ax.plot(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=cols[j], ms=2.5, alpha=0.6)
            ax.errorbar(j + 0.28, v.mean(), yerr=v.std(ddof=1), fmt="D", color=cols[j], ms=3.5, capsize=2, lw=0.9)
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=6.0)
        ax.set_xlim(-0.5, 2.6)
        ax.set_title(("(b) " if k == 0 else "(c) ") + lab, fontsize=7.5)
    fig.text(0.62, 0.005, "(b)(c)：5 次重复的 5 折交叉验证；圆点为每次重复，菱形与竖线为均值 ± 标准差",
             fontsize=6.2, color=sp.INK2, ha="center")
    sp.save(fig, OUT / "S13b-rulefit")
    print(terms[["label", "coef", "imp", "sup"]].iloc[::-1].to_string())
    print(cv.groupby("model")[["dev", "auc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["stumps", "isle", "rulefit"]
    for name in todo:
        globals()[name]()
    print("done")
