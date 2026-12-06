"""C11（CS229 讲义第 5–6 章配套译读）补充图。运行：python3 code/supfig_C11.py（任意目录均可）。
输出 figures/sup/C11-smo.pdf/.png，数字打印到屏幕并另存 code/supfig_C11.out。
  C11-kgd  CS229 5.3 节后：核化 LMS（式 (5.11)）从 beta = 0 一直迭代会插值训练数据；早停 t 步与核岭回归 lambda ≈ 1/(alpha t) 相当。
  C11-smo  CS229 6.8 节后：自己写的 SMO 在二维模拟数据上求解软间隔 SVM 的对偶问题 (6.19)–(6.21)；
           原问题目标与对偶目标从两侧逼近（强对偶），两种选对规则的对偶间隙，最终解按 KKT 条件 (6.16)–(6.18) 分三类。
全部为模拟数据，脚本里现算。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
OK = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def make_data(rng, n=60):
    """两类各 n/2 个点：y = -1 在原点附近（N(0, 0.7^2 I)），y = +1 在半径约 2.6 的环上（半径加 N(0, 0.4^2) 噪声）。
    线性分不开；两类有重叠，软间隔下会有 alpha = C 的点。"""
    m = n // 2
    r = 2.6 + 0.4 * rng.standard_normal(m)
    t = rng.uniform(0, 2 * np.pi, m)
    X = np.r_[np.c_[r * np.cos(t), r * np.sin(t)], 0.7 * rng.standard_normal((m, 2))]
    y = np.r_[np.ones(m), -np.ones(m)]
    return X, y


def rbf(A, B, sigma):
    """CS229 5.4 节的高斯核 exp(-||x - z||^2 / (2 sigma^2))。"""
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2))


def dual_obj(a, y, K):
    """CS229 式 (6.19)：W(alpha) = sum alpha - 1/2 sum_ij y_i y_j alpha_i alpha_j K_ij。"""
    v = a * y
    return a.sum() - 0.5 * v @ K @ v


def primal_obj(a, y, K, C):
    """w = sum alpha_i y_i phi(x_i)。给定 w，对 b 精确求 1/2 ||w||^2 + C sum max(0, 1 - y (w'phi(x) + b)) 的最小值
    （对 b 是凸分段线性函数，最小值在某个折点上）。全部用核矩阵算：||w||^2 = v'Kv，w'phi(x_i) = (Kv)_i。"""
    v = a * y
    u = K @ v
    cand = y - u                                   # 第 i 个点恰在间隔边界上时的 b
    hinge = np.maximum(0.0, 1.0 - y[None, :] * (u[None, :] + cand[:, None])).sum(1)
    k = np.argmin(hinge)
    return 0.5 * v @ u + C * hinge[k], cand[k]


def smo(K, y, C, rule, rng, max_iter=3000, tol=1e-10):
    """每次只改一对 (alpha_i, alpha_j)：沿 sum alpha y = 0 的直线精确求最大值，再截到 [L, H]（CS229 6.8.2 节）。
    rule = "maxviol"：选违反 KKT 条件最严重的一对（Keerthi 等 2001；libsvm 2.8 版以前的做法，之后改用二阶信息选 j）；
    rule = "random"：i 取违反最严重的点，j 随机取一个能动的点（CS229 课程作业“简化 SMO”的思路）。"""
    n = len(y)
    a = np.zeros(n)
    hist = []
    for it in range(max_iter):
        P, b = primal_obj(a, y, K, C)
        W = dual_obj(a, y, K)
        hist.append((P, W))
        if P - W < tol:
            break
        E = K @ (a * y) - y                        # E_t = u_t - y_t，不含 b（b 在 E_i - E_j 中抵消）
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))
        low = ((y < 0) & (a < C)) | ((y > 0) & (a > 0))
        i = np.flatnonzero(up)[np.argmin(E[up])]
        if rule == "maxviol":
            j = np.flatnonzero(low)[np.argmax(E[low])]
        else:
            cand = np.flatnonzero(low & (np.arange(n) != i))
            j = rng.choice(cand)
        if y[i] != y[j]:
            L, H = max(0.0, a[j] - a[i]), min(C, C + a[j] - a[i])
        else:
            L, H = max(0.0, a[i] + a[j] - C), min(C, a[i] + a[j])
        eta = K[i, i] + K[j, j] - 2 * K[i, j]
        if H - L < 1e-14 or eta <= 1e-14:
            if rule == "maxviol":                  # 确定性选对时同一对会反复选中，避免死循环
                break
            continue
        aj = np.clip(a[j] + y[j] * (E[i] - E[j]) / eta, L, H)
        a[i] += y[i] * y[j] * (a[j] - aj)
        a[j] = aj
        for t in (i, j):                           # 舍入误差会留下 1e-17 这样的“正数”，使这一对卡住不动；贴回边界
            if a[t] < 1e-12 * C:
                a[t] = 0.0
            elif a[t] > C * (1 - 1e-12):
                a[t] = C
    _, b = primal_obj(a, y, K, C)
    return a, b, np.array(hist)


def kgd():
    """式 (5.11) 的向量形式 beta := beta + alpha (y - K beta)，从 0 出发。用 K 的特征分解写出第 t 步的闭式解：
    K beta_t = sum_j [1 - (1 - alpha lam_j)^t] u_j u_j' y；核岭回归 K (K + lambda I)^{-1} y 的因子为 lam_j / (lam_j + lambda)。"""
    rng = np.random.default_rng(5)
    n, noise, sig = 40, 0.3, 0.1
    x = np.sort(rng.uniform(0, 1, n))
    f = lambda u: np.sin(2 * np.pi * u) + 0.5 * np.cos(6 * np.pi * u) * u   # noqa: E731
    y = f(x) + noise * rng.standard_normal(n)
    X = x[:, None]
    K = rbf(X, X, sig)
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0.0)
    alpha = 1 / lam.max()
    g = np.linspace(0, 1, 400)
    Kg = rbf(g[:, None], X, sig)
    uy = U.T @ y

    def beta_gd(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(lam > 1e-15, -np.expm1(t * np.log1p(-np.minimum(alpha * lam, 1 - 1e-15))) / lam, alpha * t)
        return U @ (c * uy)

    def beta_ridge(L):
        return U @ (uy / (lam + L))

    def errs(b):
        return np.mean((K @ b - y) ** 2), np.mean((Kg @ b - f(g)) ** 2)

    ts = np.unique(np.round(np.logspace(0, 9, 91)))
    E_gd = np.array([errs(beta_gd(t)) for t in ts])
    E_rr = np.array([errs(beta_ridge(1 / (alpha * t))) for t in ts])
    say("== C11-kgd")
    say(f"  n = {n}，x ~ U(0,1)，y = f(x) + N(0, {noise}^2)；Gaussian 核 sigma = {sig}；步长 alpha = 1/最大特征值 = {alpha:.4f}")
    say(f"  核矩阵特征值：最大 {lam.max():.2f}，最小 {lam.min():.2e}，小于 1e-6 的有 {(lam < 1e-6).sum()} 个")
    k1, k2 = np.argmin(E_gd[:, 1]), np.argmin(E_rr[:, 1])
    say(f"  梯度下降：与真函数的均方误差在 t = {ts[k1]:.0f} 时最小 {E_gd[k1, 1]:.4f}（此时训练均方误差 {E_gd[k1, 0]:.4f}）；"
        f"t = 1e9 时训练均方误差 {E_gd[-1, 0]:.2e}，与真函数的均方误差 {E_gd[-1, 1]:.3f}")
    say(f"  核岭回归（lambda = 1/(alpha t)）：最优在 t = {ts[k2]:.0f}（lambda = {1 / (alpha * ts[k2]):.2e}），与真函数的均方误差 {E_rr[k2, 1]:.4f}")
    r = E_gd[:, 1] / E_rr[:, 1]
    say(f"  同一 t 下两者与真函数均方误差之比：范围 {r.min():.2f}–{r.max():.2f}，中位数 {np.median(r):.2f}")
    say(f"  噪声方差 {noise ** 2:.3f}（训练均方误差降到它以下就开始拟合噪声）")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
    ax = axs[0]
    ax.scatter(x, y, s=8, color="0.45", zorder=3, label="训练数据")
    ax.plot(g, f(g), color="0.2", lw=0.8, ls=":", label="真函数")
    t_show = (ts[k1], 1e6)
    for t, col in zip(t_show, (OK[4], OK[5])):
        ax.plot(g, Kg @ beta_gd(t), color=col, lw=1.1, label=f"迭代 {t:.0f} 步" if t < 1e5 else "迭代 $10^6$ 步")
    ax.plot(g, Kg @ beta_ridge(1 / (alpha * ts[k1])), color=OK[0], lw=1.0, ls="--", label=r"核岭回归 $\lambda = 1/(\alpha t)$")
    ax.set_ylim(-2.0, 3.6)          # 上方留出图例的位置
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("(a) 早停与一直迭代", fontsize=8.5)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.4, ncol=1)
    ax = axs[1]
    lt = np.log10(ts)
    ax.plot(lt, E_gd[:, 0], color=OK[4], lw=1.0, ls="--", label="训练误差（梯度下降）")
    ax.plot(lt, E_gd[:, 1], color=OK[4], lw=1.2, label="与真函数的误差（梯度下降）")
    ax.plot(lt, E_rr[:, 1], color=OK[0], lw=1.0, ls="-.", label=r"与真函数的误差（核岭回归）")
    ax.axhline(noise ** 2, color="0.6", lw=0.6, ls=":")
    ax.set_xticks([0, 3, 6, 9])
    ax.set_xticklabels(["1", "$10^3$", "$10^6$", "$10^9$"])
    ax.set_xlabel(r"迭代步数 $t$（核岭回归取 $\lambda = 1/(\alpha t)$）")
    ax.set_ylabel("均方误差")
    ax.set_ylim(0, 0.35)
    ax.set_title("(b) 迭代步数就是调节参数", fontsize=8.5)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.6)
    ax = axs[2]
    ll = np.logspace(np.log10(max(lam.min(), 1e-12)), np.log10(lam.max()), 300)
    for t, col in ((ts[k1], OK[4]), (1e6, OK[5])):
        ax.plot(np.log10(ll), 1 - (1 - alpha * ll) ** t, color=col, lw=1.2, label=f"梯度下降 {t:.0f} 步" if t < 1e5 else "梯度下降 $10^6$ 步")
        L = 1 / (alpha * t)
        ax.plot(np.log10(ll), ll / (ll + L), color=col, lw=1.0, ls="--", label=r"核岭回归 $\lambda = 1/(\alpha t)$" if t < 1e5 else None)
    ax.plot(np.log10(lam[lam > 1e-12]), np.full((lam > 1e-12).sum(), -0.06), "|", color="0.4", ms=5)
    ax.set_xticks([-12, -8, -4, 0])
    ax.set_xticklabels(["$10^{-12}$", "$10^{-8}$", "$10^{-4}$", "1"])
    ax.set_xlabel(r"核矩阵的特征值 $\lambda_j$")
    ax.set_ylabel("该方向保留的比例")
    ax.set_title("(c) 两者都压缩小特征值方向", fontsize=8.5)
    ax.set_ylim(-0.1, 1.6)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.6)
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "C11-kgd")


def figure():
    rng = np.random.default_rng(3)
    X, y = make_data(rng)
    C, sigma = 1.0, 1.0
    n = len(y)
    K = rbf(X, X, sigma)
    say("== C11-smo")
    say(f"  n = {n}（两类各 {n // 2}），二维：y = -1 在原点附近，y = +1 在半径约 2.6 的环上；高斯核 sigma = {sigma}，C = {C}")
    say(f"  核矩阵最小特征值 {np.linalg.eigvalsh(K).min():.2e}（半正定）")
    a, b, h1 = smo(K, y, C, "maxviol", rng)
    _, _, h2 = smo(K, y, C, "random", np.random.default_rng(0))
    g1, g2 = h1[:, 0] - h1[:, 1], h2[:, 0] - h2[:, 1]
    say(f"  起点 alpha = 0：原问题目标 {h1[0, 0]:.3f}，对偶目标 {h1[0, 1]:.3f}")
    say(f"  最优值：原问题 {h1[-1, 0]:.6f}，对偶 {h1[-1, 1]:.6f}（最大违反对，{len(h1) - 1} 步停）")
    for thr in (1e-1, 1e-3, 1e-6):
        f1 = np.flatnonzero(g1 < thr)
        f2 = np.flatnonzero(g2 < thr)
        say(f"  对偶间隙首次 < {thr:g}：最大违反对第 {f1[0] if len(f1) else '>' + str(len(g1))} 步，"
            f"随机配对第 {f2[0] if len(f2) else '>' + str(len(g2))} 步")
    from sklearn.svm import SVC
    m = SVC(kernel="rbf", gamma=1 / (2 * sigma ** 2), C=C, tol=1e-8).fit(X, y)
    ask = np.zeros(n)
    ask[m.support_] = np.abs(m.dual_coef_[0])
    say(f"  与 sklearn SVC（libsvm）对照：alpha 最大差 {np.abs(a - ask).max():.1e}，b 差 {abs(b - m.intercept_[0]):.1e}")
    f = K @ (a * y) + b
    marg = y * f
    eps = 1e-6
    z0, zc = a < eps, a > C - eps
    fr = ~z0 & ~zc
    say(f"  alpha = 0：{z0.sum()} 个，y f(x) 最小 {marg[z0].min():.4f}（KKT 条件 (6.16) 要求 ≥ 1）")
    say(f"  0 < alpha < C：{fr.sum()} 个，y f(x) 范围 {marg[fr].min():.4f}–{marg[fr].max():.4f}（(6.18) 要求 = 1）")
    say(f"  alpha = C：{zc.sum()} 个，y f(x) 最大 {marg[zc].max():.4f}（(6.17) 要求 ≤ 1），其中分错 {int((marg[zc] < 0).sum())} 个")
    say(f"  训练错误 {int((marg < 0).sum())}/{n}；支持向量 {int((~z0).sum())} 个")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
    ax = axs[0]
    k = len(h1)
    ax.plot(np.arange(k), h1[:, 0], color=OK[5], lw=1.1, label="原问题目标（取最优 $b$）")
    ax.plot(np.arange(k), h1[:, 1], color=OK[4], lw=1.1, label="对偶目标 $W(\\alpha)$")
    ax.axhline(h1[-1, 1], color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("SMO 迭代步数（每步改一对）")
    ax.set_ylabel("目标函数值")
    ax.set_ylim(0, None)
    ax.set_xlim(0, 150)
    ax.set_title("(a) 两个目标从两侧逼近", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.3, loc="center right")
    ax = axs[1]
    ax.plot(np.arange(len(g1)), np.log10(np.maximum(g1, 1e-12)), color=OK[4], lw=1.1, label="选违反最严重的一对")
    ax.plot(np.arange(len(g2)), np.log10(np.maximum(g2, 1e-12)), color=OK[0], lw=1.1, label="第二个随机选")
    ax.set_yticks([-12, -9, -6, -3, 0])
    ax.set_xlabel("SMO 迭代步数")
    ax.set_ylabel("lg（对偶间隙）")
    ax.set_title("(b) 选对规则决定收敛快慢", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    ax = axs[2]
    lim = np.array([X.min(0) - 0.5, X.max(0) + [0.5, 1.9]])         # 上方留出图例的位置
    g = np.linspace(lim[0, 0], lim[1, 0], 200), np.linspace(lim[0, 1], lim[1, 1], 200)
    G = np.c_[np.repeat(g[0], len(g[1])), np.tile(g[1], len(g[0]))]
    F = (rbf(G, X, sigma) @ (a * y) + b).reshape(len(g[0]), len(g[1])).T
    ax.contour(g[0], g[1], F, levels=[-1, 0, 1], colors="0.3", linewidths=[0.6, 0.9, 0.6], linestyles=["--", "-", "--"])
    groups = ((z0, "0.6", 16, r"$\alpha_i = 0$"), (fr, OK[4], 26, r"$0 < \alpha_i < C$"), (zc, OK[5], 26, r"$\alpha_i = C$"))
    for sel, col, sz, lab in groups:                # 叉为 y = +1，圈为 y = -1（CS229 的画法）
        ax.scatter(*X[sel & (y > 0)].T, marker="x", s=sz, color=col, lw=1.0 if col != "0.6" else 0.7)
        ax.scatter(*X[sel & (y < 0)].T, marker="o", s=sz, facecolors="none", edgecolors=col,
                   lw=1.0 if col != "0.6" else 0.7, label=lab)
    ax.set_xlim(lim[:, 0])
    ax.set_ylim(lim[:, 1])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("(c) 最终解的三类点", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.0, loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "C11-smo")


if __name__ == "__main__":
    kgd()
    figure()
    (HERE / "code" / "supfig_C11.out").write_text("\n".join(LOG) + "\n")
