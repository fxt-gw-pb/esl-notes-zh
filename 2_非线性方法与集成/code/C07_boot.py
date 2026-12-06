"""C07 复现：CASI 第 10–11 章的标准误与自助法置信区间（约 1 分钟）。

数据 data/C07_student_score.csv：CASI 表 3.1 的 22 名学生，五科成绩取自 R 包 bootstrap 的 scor
（88 名学生，按力学、向量两科成绩逐人唯一配上），相关矩阵、特征值与 CASI 表 10.1 完全一致。

(1) 特征值比 (10.22)：刀切法标准误 (10.6)、非参数自助法 (10.16)、参数自助法 (10.49)，图 10.2、10.6。
(2) 表 11.3：特征值比的标准、百分位、BC、BCa 区间。
(3) 表 11.1：相关系数的各种区间，Neyman 构造的精确区间，自助法 t (11.54)。
(4) 表 11.2：Poisson，观测 10。
(5) 式 (11.40) 的符号：两种写法的 a 与 CASI 给出的数值对照。
用法：taskpolicy -b python3 -u code/C07_boot.py > code/C07_boot.out
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats, special, integrate, optimize

HERE = Path(__file__).resolve().parent
X = pd.read_csv(HERE / "data" / "C07_student_score.csv").drop(columns="student").to_numpy(float)
n = X.shape[0]
B = 2000
z = stats.norm.ppf


def eigenratio(x):
    e = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))
    return e[-1] / e.sum()


def corr12(x):
    return np.corrcoef(x[:, 0], x[:, 1])[0, 1]


def jack(x, s):
    """刀切法重复值 θ̂_(i) (10.5)。"""
    return np.array([s(np.delete(x, i, axis=0)) for i in range(len(x))])


def se_jack(th_i):
    m = len(th_i)
    return np.sqrt((m - 1) / m * np.sum((th_i - th_i.mean()) ** 2))  # (10.6)


def accel(th_i, sign=+1):
    """sign=+1：Efron 与 Tibshirani（1993）式 (14.15)，Σ(θ̂_(·) − θ̂_(i))³；sign=−1：CASI 式 (11.40) 印的 Σ(θ̂_(i) − θ̂_(·))³。"""
    d = sign * (th_i.mean() - th_i)
    return np.sum(d ** 3) / (6 * np.sum(d ** 2) ** 1.5)


def boot_np(x, s, B, rng):
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return np.array([s(x[i]) for i in idx])


def boot_par(x, s, B, rng):
    mu, S = x.mean(0), np.cov(x, rowvar=False, bias=True)  # MLE 协方差；对特征值比、相关系数等尺度不变的统计量，取 bias=False 结果相同
    return np.array([s(rng.multivariate_normal(mu, S, size=len(x))) for _ in range(B)])


def intervals(th, tb, a, alpha=(0.025, 0.975)):
    """标准 (11.1)、百分位 (11.18)、BC (11.33)、BCa (11.39)；分位数按 Ĝ⁻¹ 取经验分位数。"""
    se = tb.std(ddof=1)
    p0 = np.mean(tb <= th)  # (11.31)
    z0 = z(p0)  # (11.32)
    out = {"标准": [th + z(al) * se for al in alpha],
           "百分位": [np.quantile(tb, al) for al in alpha],
           "BC": [np.quantile(tb, stats.norm.cdf(2 * z0 + z(al))) for al in alpha]}
    if a is not None:
        out["BCa"] = [np.quantile(tb, stats.norm.cdf(z0 + (z0 + z(al)) / (1 - a * (z0 + z(al))))) for al in alpha]
    return out, z0, se


def show(d, fmt="%.3f"):
    return "；".join("%s (%s, %s)" % (k, fmt % v[0], fmt % v[1]) for k, v in d.items())


rng = np.random.default_rng(1007)

# ---------- (1) 特征值比的标准误 ----------
th = eigenratio(X)
thj = jack(X, eigenratio)
tb_np = boot_np(X, eigenratio, B, rng)
tb_p = boot_par(X, eigenratio, B, rng)
print("(1) 特征值比 θ̂ = %.3f（CASI 0.693）" % th)
print("    刀切法标准误 %.3f（CASI 图 10.2：0.083）" % se_jack(thj))
print("    非参数自助法标准误 %.3f（B = 2000；CASI 0.075）；参数自助法 %.3f（CASI 图 10.6：0.070）"
      % (tb_np.std(ddof=1), tb_p.std(ddof=1)))
reps = {b: [boot_np(X, eigenratio, b, np.random.default_rng(3000 + r)).std(ddof=1) for r in range(20)] for b in (25, 200, 2000)}
print("    蒙特卡罗波动（20 组种子）：" + "；".join("B = %d 时 %.3f ± %.4f" % (b, np.mean(v), np.std(v, ddof=1)) for b, v in reps.items()))

# ---------- (2) 表 11.3 ----------
a_np = accel(thj)
iv, z0, _ = intervals(th, tb_np, a_np)
print("(2) 表 11.3 非参数：z0 = %.3f，a = %.3f（CASI z0 = −0.049，a = 0.051）" % (z0, a_np))
print("    " + show(iv))
print("    CASI：标准 (.545, .840)；百分位 (.517, .818)；BC (.507, .813)；BCa (.523, .828)")
ivp, z0p, _ = intervals(th, tb_p, 0.058)
print("    参数（BCa 用 CASI 给出的 a = 0.058）：z0 = %.3f；%s" % (z0p, show(ivp)))
zp = [z(np.mean(boot_par(X, eigenratio, B, np.random.default_rng(6000 + r)) <= th)) for r in range(10)]
print("    参数自助法的 z0，10 组种子：%.3f ± %.3f（CASI −0.029）。z0 < 0 时 BC 的两个端点都应低于百分位法；原书参数列 BC 上限 .828 高于百分位法的 .815，与此矛盾" % (np.mean(zp), np.std(zp, ddof=1)))
ivp2, z0p2, _ = intervals(th, boot_par(X, eigenratio, 20000, np.random.default_rng(6100)), 0.058)
print("    参数，B = 20000（上面 B = 2000 那一组的 z0 偏离较大）：z0 = %.3f；%s" % (z0p2, show(ivp2)))
zp2 = [z0p2] + [z(np.mean(boot_par(X, eigenratio, 20000, np.random.default_rng(7100 + r)) <= th)) for r in range(4)]
print("    参数，B = 20000 的 5 组种子：z0 = %s，均值 %.3f" % (", ".join("%.3f" % v for v in zp2), np.mean(zp2)))
print("    CASI：标准 (.556, .829)；百分位 (.542, .815)；BC (.523, .828)；BCa (.555, .820)")
# 区间端点的蒙特卡罗波动
ends = []
for r in range(20):
    t2 = boot_np(X, eigenratio, B, np.random.default_rng(4000 + r))
    d, zz, _ = intervals(th, t2, a_np)
    ends.append([d["百分位"][0], d["百分位"][1], d["BCa"][0], d["BCa"][1], zz])
ends = np.array(ends)
print("    20 组种子（B = 2000）：百分位下限 %.3f ± %.3f、上限 %.3f ± %.3f；BCa 下限 %.3f ± %.3f、上限 %.3f ± %.3f；z0 %.3f ± %.3f"
      % tuple(np.ravel([[ends[:, k].mean(), ends[:, k].std(ddof=1)] for k in range(5)])))

# ---------- (3) 表 11.1：相关系数 ----------
Y = X[:, :2]
r0 = corr12(Y)
rj = jack(Y, corr12)
rb_np = boot_np(Y, corr12, B, rng)
rb_p = boot_par(Y, corr12, B, rng)
a_r = accel(rj)
iv_np, z0n, se_n = intervals(r0, rb_np, a_r)
iv_p, z0pp, se_p = intervals(r0, rb_p, 0.005)
print("(3) 相关系数 θ̂ = %.3f（CASI 0.498）；刀切法标准误 %.3f" % (r0, se_jack(rj)))
print("    非参数：z0 = %.3f，a = %.3f（CASI 0.000、0.006）；%s" % (z0n, a_r, show(iv_np, "%.2f")))
print("    CASI 非参数：标准 (.18, .82)；百分位 (.13, .76)；BC (.13, .76)；BCa (.12, .76)")
print("    参数（BCa 用 CASI 给出的 a = 0.005）：z0 = %.3f（CASI −0.055）；%s" % (z0pp, show(iv_p, "%.2f")))
print("    CASI 参数：标准 (.17, .83)；百分位 (.11, .77)；BC (.08, .75)；BCa (.08, .75)；精确 (.09, .75)")
pp = np.mean(rb_np <= r0), np.mean(rb_p <= r0)
print("    p0 = #{θ̂* ≤ θ̂}/B：非参数 %.3f，参数 %.3f（参数自助法的 B = ∞ 版本见下）" % pp)


def r_pdf(r, rho, m):
    """二元正态样本相关系数的精确密度（Hotelling 1953 的超几何形式），m 为样本量。"""
    lg = special.gammaln
    c = (m - 2) * np.exp(lg(m - 1) - lg(m - 0.5)) / np.sqrt(2 * np.pi)
    return (c * (1 - rho ** 2) ** ((m - 1) / 2) * (1 - r ** 2) ** ((m - 4) / 2)
            * (1 - rho * r) ** (1.5 - m) * special.hyp2f1(0.5, 0.5, m - 0.5, (1 + rho * r) / 2))


def r_sf(r, rho, m):
    return integrate.quad(r_pdf, r, 1, args=(rho, m), limit=200)[0]


tot = integrate.quad(r_pdf, -1, 1, args=(0.3, n))[0]
lo = optimize.brentq(lambda rho: r_sf(r0, rho, n) - 0.025, -0.9, r0)
hi = optimize.brentq(lambda rho: r_sf(r0, rho, n) - 0.975, r0, 0.99)
cdf_r = lambda t: 1 - r_sf(t, r0, n)
p0x = cdf_r(r0)
z0x = z(p0x)
qx = lambda p: optimize.brentq(lambda t: cdf_r(t) - p, -0.99, 0.999)
m1 = integrate.quad(lambda t: t * r_pdf(t, r0, n), -1, 1)[0]
sdx = np.sqrt(integrate.quad(lambda t: t * t * r_pdf(t, r0, n), -1, 1)[0] - m1 ** 2)
ex = {"标准": [r0 - 1.96 * sdx, r0 + 1.96 * sdx], "百分位": [qx(0.025), qx(0.975)],
      "BC": [qx(stats.norm.cdf(2 * z0x + zz)) for zz in (-1.96, 1.96)],
      "BCa": [qx(stats.norm.cdf(z0x + (z0x + zz) / (1 - 0.005 * (z0x + zz)))) for zz in (-1.96, 1.96)]}
print("    参数列按 ρ = 0.498 时 r 的精确分布计算（相当于 B = ∞）：p0 = %.3f，z0 = %.3f（CASI 式 (11.30)：0.478；z0 = −0.055）；%s"
      % (p0x, z0x, show(ex)))
U = ((Y[:, 0] - Y[:, 0].mean()) / Y[:, 0].std()) * ((Y[:, 1] - Y[:, 1].mean()) / Y[:, 1].std())
U = U - r0 * (((Y[:, 0] - Y[:, 0].mean()) / Y[:, 0].std()) ** 2 + ((Y[:, 1] - Y[:, 1].mean()) / Y[:, 1].std()) ** 2) / 2
print("    非参数的 a：刀切法 (11.40) %.3f，无穷小刀切法（经验影响函数）%.3f，CASI 0.006；用 a = 0.006 时 BCa (%.3f, %.3f)"
      % (a_r, np.sum(U ** 3) / (6 * np.sum(U ** 2) ** 1.5), *intervals(r0, rb_np, 0.006)[0]["BCa"]))
fz = np.tanh(np.arctanh(r0) + np.array([-1, 1]) * 1.96 / np.sqrt(n - 3))
print("    精确区间（Neyman 构造，密度积分为 %.6f）：(%.3f, %.3f)；Fisher z 变换的近似区间 tanh(φ̂ ± 1.96/√19) = (%.3f, %.3f)（CASI 图 11.1 与式 (11.5)：0.093、0.751）"
      % (tot, lo, hi, fz[0], fz[1]))
se_f = lambda r: (1 - r ** 2) / np.sqrt(n - 3)
idx = rng.integers(0, n, size=(B, n))
tstar = np.array([(corr12(Y[i]) - r0) / se_f(corr12(Y[i])) for i in idx])
tq = np.quantile(tstar, [0.025, 0.975])
print("    自助法 t：t* 的 2.5%%、97.5%% 分位数 (%.2f, %.2f)（CASI (−1.64, 2.59)）；区间 (%.3f, %.3f)（CASI (0.051, 0.781)）"
      % (tq[0], tq[1], r0 - se_f(r0) * tq[1], r0 - se_f(r0) * tq[0]))
bt = []
for r in range(20):
    ii = np.random.default_rng(5000 + r).integers(0, n, size=(B, n))
    rr = np.array([corr12(Y[i]) for i in ii])
    q2 = np.quantile((rr - r0) / se_f(rr), [0.025, 0.975])
    bt.append([q2[0], q2[1], r0 - se_f(r0) * q2[1], r0 - se_f(r0) * q2[0]])
bt = np.array(bt)
print("    20 组种子：t* 分位数 (%.2f ± %.2f, %.2f ± %.2f)，区间下限 %.3f ± %.3f（%.3f–%.3f）、上限 %.3f ± %.3f"
      % (bt[:, 0].mean(), bt[:, 0].std(ddof=1), bt[:, 1].mean(), bt[:, 1].std(ddof=1), bt[:, 2].mean(), bt[:, 2].std(ddof=1),
         bt[:, 2].min(), bt[:, 2].max(), bt[:, 3].mean(), bt[:, 3].std(ddof=1)))

# ---------- (4) 表 11.2：Poisson ----------
lam = 10.0


def g_mid(t, mu):
    """把 Poisson 的原子在整数点对半分后，在相邻整数之间线性插值得到的连续分布函数。"""
    k = np.floor(t)
    f = lambda j: stats.poisson.cdf(j - 1, mu) + 0.5 * stats.poisson.pmf(j, mu)
    return f(k) + (t - k) * (f(k + 1) - f(k))


def g_inv(p, mu):
    return optimize.brentq(lambda t: g_mid(t, mu) - p, 0.0, 60.0)


def tails(t):
    """真参数为 t 时，观测落在 10 之上、之下的概率（10 处的原子对半分）。"""
    above = stats.poisson.sf(10, t) + 0.5 * stats.poisson.pmf(10, t)
    return above, 1 - above


z0P = z(g_mid(lam, lam))
aP = z0P
rows = {"标准": [lam + z(al) * np.sqrt(lam) for al in (0.025, 0.975)],
        "百分位": [g_inv(al, lam) for al in (0.025, 0.975)],
        "BC": [g_inv(stats.norm.cdf(2 * z0P + z(al)), lam) for al in (0.025, 0.975)],
        "BCa": [g_inv(stats.norm.cdf(z0P + (z0P + z(al)) / (1 - aP * (z0P + z(al)))), lam) for al in (0.025, 0.975)],
        "精确": [optimize.brentq(lambda t: tails(t)[0] - 0.025, 1, 10), optimize.brentq(lambda t: tails(t)[1] - 0.025, 10, 40)]}
print("(4) 表 11.2：z0 = a = %.3f（CASI 0.050；Poisson 的偏度 / 6 = %.3f）" % (z0P, 1 / (6 * np.sqrt(lam))))
for k, (l, u) in rows.items():
    print("    %-4s (%.2f, %.2f)  在上：%.3f  在下：%.3f" % (k, l, u, tails(l)[0], tails(u)[1]))
print("    CASI：标准 (3.80, 16.20) .004/.055；百分位 (4.18, 16.73) .007/.042；BC (4.41, 17.10) .010/.036；BCa (5.02, 17.96) .023/.023；精确 (5.08, 17.82)")
# 另一种连续化：G(t) = Q(t + 1/2, λ)（正则化上不完全 Γ 函数，在整数点之间光滑插值）
g_gam = lambda t, mu: special.gammaincc(t + 0.5, mu)
g_gam_inv = lambda p, mu: optimize.brentq(lambda t: g_gam(t, mu) - p, 0.0, 60.0)
z0G = z(g_gam(lam, lam))
rowsG = {"百分位": [g_gam_inv(al, lam) for al in (0.025, 0.975)],
         "BC": [g_gam_inv(stats.norm.cdf(2 * z0G + z(al)), lam) for al in (0.025, 0.975)],
         "BCa": [g_gam_inv(stats.norm.cdf(z0G + (z0G + z(al)) / (1 - z0G * (z0G + z(al)))), lam) for al in (0.025, 0.975)]}
print("    （原书没说明怎样把 Poisson 分布连续化。上面在整数点把原子对半分、其间线性插值，标准、百分位、BC 与原书一致。"
      "改用 Γ 函数连续化 Q(t + 1/2, 10)：z0 = a = %.3f；%s）" % (z0G, show(rowsG, "%.2f")))

# ---------- (5) 式 (11.40) 的符号 ----------
print("(5) 式 (11.40)：按 Σ(θ̂_(·) − θ̂_(i))³ 算，特征值比 a = %.3f、相关系数 a = %.3f；按原书印的 Σ(θ̂_(i) − θ̂_(·))³ 算，分别为 %.3f、%.3f（CASI 表 11.3：0.051；表 11.1：0.006）"
      % (accel(thj), accel(rj), accel(thj, -1), accel(rj, -1)))
iv_wrong, _, _ = intervals(th, tb_np, accel(thj, -1))
print("    特征值比用原书符号时的 BCa：(%.3f, %.3f)" % tuple(iv_wrong["BCa"]))
