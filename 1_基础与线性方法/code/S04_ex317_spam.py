"""习题 3.17：在 spam 数据上重做表 3.3（S04 解答提要所引数字的来源）。

数据 code/data/S04_spam.csv 由 ElemStatLearn 包的 spam 数据导出（4601 x 58，spam 1813 封）。
初稿由 Gemini 编写，Claude 运行核对。运行约 7 分钟（本机约 3 核）：taskpolicy -b python3 code/S04_ex317_spam.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.cross_decomposition import PLSRegression

from pathlib import Path
spam = pd.read_csv(Path(__file__).resolve().parent / "data" / "S04_spam.csv")
X_all = spam.iloc[:, :57].to_numpy(dtype=float)
y_all = (spam["spam"] == "spam").astype(float).to_numpy()

def forward_stepwise_path(X, y):
    """Return list of (selected_indices, beta_full) for subset sizes k=0..p via QR/orthogonalization."""
    N, p = X.shape
    yc = y - y.mean()
    # QR incremental forward stepwise
    selected = []
    remaining = list(range(p))
    Q_cols = []
    r = yc.copy()
    betas = [np.zeros(p)]
    subsets = [[]]
    # Work with centered X
    Xc = X - X.mean(axis=0)
    for k in range(p):
        # Orthogonalize remaining columns against Q_cols
        best_j, best_gain = None, -1.0
        for j in remaining:
            v = Xc[:, j].copy()
            for q in Q_cols:
                v = v - (q @ v) * q
            nv2 = v @ v
            if nv2 < 1e-15:
                continue
            gain = (v @ r) ** 2 / nv2
            if gain > best_gain:
                best_gain = gain
                best_j = j
                best_v = v
        selected.append(best_j)
        remaining.remove(best_j)
        q_new = best_v / np.linalg.norm(best_v)
        Q_cols.append(q_new)
        r = r - (q_new @ r) * q_new
        b = np.zeros(p)
        b[selected] = np.linalg.lstsq(Xc[:, selected], yc, rcond=None)[0]
        betas.append(b)
        subsets.append(list(selected))
    return subsets, np.array(betas)

def pls_betas_all(X, y):
    """Exact ESL Algorithm 3.3 PLS coefficients for m = 0, 1, ..., p."""
    N, p = X.shape
    yc = y - y.mean()
    X_curr = X.copy()
    T_curr = np.eye(p)
    betas = [np.zeros(p)]
    beta = np.zeros(p)
    for m in range(p):
        phi = X_curr.T @ yc
        z = X_curr @ phi
        w = T_curr @ phi
        zz = z @ z
        if zz < 1e-24:
            betas.append(beta.copy())
            continue
        theta = (z @ yc) / zz
        beta = beta + theta * w
        betas.append(beta.copy())
        proj = (z @ X_curr) / zz
        X_curr = X_curr - np.outer(z, proj)
        T_curr = T_curr - np.outer(w, proj)
    return np.array(betas)

def pcr_betas_all(X, y):
    """PCR coefficients for m = 0, 1, ..., p using SVD of centered X."""
    N, p = X.shape
    yc = y - y.mean()
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt.T
    uty = U.T @ yc
    betas = [np.zeros(p)]
    beta = np.zeros(p)
    for m in range(p):
        if d[m] > 1e-12:
            beta = beta + (uty[m] / d[m]) * V[:, m]
        betas.append(beta.copy())
    return np.array(betas)

def select_1se(cv_errors_fold):
    """cv_errors_fold: shape (K, n_params), ordered from least complex (index 0) to most complex.
    Returns (idx_min, idx_1se, mean_cv, se_cv)."""
    mean_cv = cv_errors_fold.mean(axis=0)
    se_cv = cv_errors_fold.std(axis=0, ddof=1) / np.sqrt(cv_errors_fold.shape[0])
    idx_min = int(np.argmin(mean_cv))
    thresh = mean_cv[idx_min] + se_cv[idx_min]
    idx_1se = int(np.where(mean_cv <= thresh)[0][0])
    return idx_min, idx_1se, mean_cv, se_cv

def eval_pred(y_true, y_hat):
    sq = (y_true - y_hat) ** 2
    mse = sq.mean()
    mse_se = sq.std(ddof=1) / np.sqrt(len(y_true))
    mis = ((y_hat > 0.5).astype(float) != y_true).astype(float)
    err = mis.mean()
    err_se = mis.std(ddof=1) / np.sqrt(len(y_true))
    return mse, mse_se, err, err_se

def run_experiment(X_raw, y_raw, seed=2026, transform_name="raw"):
    rng = np.random.default_rng(seed)
    N = len(y_raw)
    perm = rng.permutation(N)
    # Match ESL p. 301: 3065 train, 1536 test
    tr_idx, te_idx = perm[:3065], perm[3065:]
    X_tr_raw, y_tr = X_raw[tr_idx], y_raw[tr_idx]
    X_te_raw, y_te = X_raw[te_idx], y_raw[te_idx]

    # Standardize using training mean and SD
    mu = X_tr_raw.mean(axis=0)
    sd = X_tr_raw.std(axis=0, ddof=1)
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd
    y_bar = y_tr.mean()

    kf = KFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(kf.split(X_tr))
    p = X_tr.shape[1]

    results = {}

    # 1. Full LS
    b_ls = np.linalg.lstsq(X_tr, y_tr - y_bar, rcond=None)[0]
    yhat_ls = y_bar + X_te @ b_ls
    results["LS"] = ("p=57", 57, *eval_pred(y_te, yhat_ls))

    # 2. Forward Stepwise (proxy for Best Subset, since 2^57 is infeasible)
    cv_fs = np.zeros((10, p + 1))
    for fi, (tr_f, va_f) in enumerate(folds):
        Xf, yf = X_tr[tr_f], y_tr[tr_f]
        Xv, yv = X_tr[va_f], y_tr[va_f]
        m_f, s_f = Xf.mean(0), Xf.std(0, ddof=1)
        Xf_s = (Xf - m_f) / s_f
        Xv_s = (Xv - m_f) / s_f
        _, betas_f = forward_stepwise_path(Xf_s, yf)
        preds = yf.mean() + Xv_s @ betas_f.T  # (n_v, p+1)
        cv_fs[fi] = np.mean((yv[:, None] - preds) ** 2, axis=0)
    _, k_fs, _, _ = select_1se(cv_fs)
    _, betas_fs_full = forward_stepwise_path(X_tr, y_tr)
    yhat_fs = y_bar + X_te @ betas_fs_full[k_fs]
    results["Fwd Stepwise"] = (f"k={k_fs}", k_fs, *eval_pred(y_te, yhat_fs))

    # 3. Ridge (grid of df from 0 to 57, i.e. lambda from inf to 0)
    U_full, d_full, _ = np.linalg.svd(X_tr, full_matrices=False)
    # Choose lambda grid spanning df from 1 to 57
    lams_ridge = np.concatenate([[1e12], np.geomspace(1e5, 1e-2, 80), [0.0]])
    cv_ridge = np.zeros((10, len(lams_ridge)))
    for fi, (tr_f, va_f) in enumerate(folds):
        Xf, yf = X_tr[tr_f], y_tr[tr_f]
        Xv, yv = X_tr[va_f], y_tr[va_f]
        m_f, s_f = Xf.mean(0), Xf.std(0, ddof=1)
        Xf_s = (Xf - m_f) / s_f
        Xv_s = (Xv - m_f) / s_f
        Uf, df_s, Vtf = np.linalg.svd(Xf_s, full_matrices=False)
        uty = Uf.T @ (yf - yf.mean())
        for li, lam in enumerate(lams_ridge):
            b = Vtf.T @ ((df_s / (df_s ** 2 + lam)) * uty)
            pred = yf.mean() + Xv_s @ b
            cv_ridge[fi, li] = np.mean((yv - pred) ** 2)
    _, idx_r, _, _ = select_1se(cv_ridge)
    lam_r = lams_ridge[idx_r]
    df_r = float(np.sum(d_full ** 2 / (d_full ** 2 + lam_r)))
    b_ridge = np.linalg.solve(X_tr.T @ X_tr + lam_r * np.eye(p), X_tr.T @ (y_tr - y_bar))
    yhat_ridge = y_bar + X_te @ b_ridge
    results["Ridge"] = (f"df={df_r:.1f}, lam={lam_r:.1f}", p, *eval_pred(y_te, yhat_ridge))

    # 4. Lasso (grid of lambda from lam_max down to 0, ordered least to most complex)
    lam_max = np.max(np.abs(X_tr.T @ (y_tr - y_bar))) / len(y_tr)
    alphas_las = np.concatenate([np.geomspace(lam_max, lam_max * 1e-4, 60), [0.0]])
    cv_las = np.zeros((10, len(alphas_las)))
    for fi, (tr_f, va_f) in enumerate(folds):
        Xf, yf = X_tr[tr_f], y_tr[tr_f]
        Xv, yv = X_tr[va_f], y_tr[va_f]
        m_f, s_f = Xf.mean(0), Xf.std(0, ddof=1)
        Xf_s = (Xf - m_f) / s_f
        Xv_s = (Xv - m_f) / s_f
        mod = Lasso(alpha=alphas_las[0], fit_intercept=False, warm_start=True, max_iter=20000, tol=1e-7)
        for li, al in enumerate(alphas_las):
            if al == 0.0:
                b = np.linalg.lstsq(Xf_s, yf - yf.mean(), rcond=None)[0]
            else:
                mod.set_params(alpha=al)
                mod.fit(Xf_s, yf - yf.mean())
                b = mod.coef_
            cv_las[fi, li] = np.mean((yv - (yf.mean() + Xv_s @ b)) ** 2)
    _, idx_l, _, _ = select_1se(cv_las)
    al_l = alphas_las[idx_l]
    b_las = Lasso(alpha=al_l, fit_intercept=False, max_iter=50000, tol=1e-10).fit(X_tr, y_tr - y_bar).coef_
    nnz_l = int(np.sum(np.abs(b_las) > 1e-8))
    s_l = np.linalg.norm(b_las, 1) / np.linalg.norm(b_ls, 1)
    yhat_las = y_bar + X_te @ b_las
    results["Lasso"] = (f"s={s_l:.2f}, nz={nnz_l}", nnz_l, *eval_pred(y_te, yhat_las))

    # 5. PCR (m = 0..57)
    cv_pcr = np.zeros((10, p + 1))
    for fi, (tr_f, va_f) in enumerate(folds):
        Xf, yf = X_tr[tr_f], y_tr[tr_f]
        Xv, yv = X_tr[va_f], y_tr[va_f]
        m_f, s_f = Xf.mean(0), Xf.std(0, ddof=1)
        Xf_s = (Xf - m_f) / s_f
        Xv_s = (Xv - m_f) / s_f
        betas_p = pcr_betas_all(Xf_s, yf)
        preds = yf.mean() + Xv_s @ betas_p.T
        cv_pcr[fi] = np.mean((yv[:, None] - preds) ** 2, axis=0)
    _, m_pcr, _, _ = select_1se(cv_pcr)
    betas_pcr_full = pcr_betas_all(X_tr, y_tr)
    yhat_pcr = y_bar + X_te @ betas_pcr_full[m_pcr]
    results["PCR"] = (f"M={m_pcr}", m_pcr, *eval_pred(y_te, yhat_pcr))

    # 6. PLS (m = 0..57)
    cv_pls = np.zeros((10, p + 1))
    for fi, (tr_f, va_f) in enumerate(folds):
        Xf, yf = X_tr[tr_f], y_tr[tr_f]
        Xv, yv = X_tr[va_f], y_tr[va_f]
        m_f, s_f = Xf.mean(0), Xf.std(0, ddof=1)
        Xf_s = (Xf - m_f) / s_f
        Xv_s = (Xv - m_f) / s_f
        betas_pl = pls_betas_all(Xf_s, yf)
        preds = yf.mean() + Xv_s @ betas_pl.T
        cv_pls[fi] = np.mean((yv[:, None] - preds) ** 2, axis=0)
    _, m_pls, _, _ = select_1se(cv_pls)
    betas_pls_full = pls_betas_all(X_tr, y_tr)
    yhat_pls = y_bar + X_te @ betas_pls_full[m_pls]
    results["PLS"] = (f"M={m_pls}", m_pls, *eval_pred(y_te, yhat_pls))

    print(f"\n=== Spam Table 3.3 Replication ({transform_name}, seed={seed}, 3065/1536, 10-fold CV + 1SE) ===")
    print(f"{'Method':<14} {'Param':<20} {'Test MSE':>10} {'(SE)':>8} {'Misclass':>10} {'(SE)':>8}")
    for k, (param, _, mse, mse_se, err, err_se) in results.items():
        print(f"{k:<14} {param:<20} {mse:10.4f} {mse_se:8.4f} {err:10.4f} {err_se:8.4f}")
    return results

# Run raw standardized on 3 seeds to assess split stability, plus log(x+0.1) transform (ESL p. 301)
for s in [1, 42, 2026]:
    run_experiment(X_all, y_all, seed=s, transform_name="raw")
run_experiment(np.log(X_all + 0.1), y_all, seed=1, transform_name="log(x+0.1)")
