# V1 记分牌（第一版）：卷一学过的模型在 SAheart（二分类）与 prostate（连续结局）上的样本外表现。
# 运行：在卷一目录下 taskpolicy -b Rscript code/V1_scoreboard.R > code/V1_scoreboard.out（单核，约 5 分钟）。
#
# 方案（两份数据相同）：
#   - 20 次重复的 10 折交叉验证；同一次重复里各模型用同一套分折（配对比较）。SAheart 的分折按 chd 分层。
#   - 调参只在外层训练折内部做（嵌套）：内层 10 折交叉验证（各方法共用同一套内层分折，SAheart 按 chd 分层），
#     主结果按交叉验证误差最小选 lambda、子集大小或成分数；prostate 另报一倍标准误规则（原书表 3.3 的做法）作对照。
#   - 指标：每次重复把 10 折的样本外预测拼起来算一次，再对 20 次重复取平均（另给重复间标准差）。
#   - 模型之间的差：各折分别算差，用 Nadeau 与 Bengio（2003）修正的重复交叉验证 t 区间
#     （方差乘以 1/(kR) + n_test/n_train，近似计入各折训练集重叠造成的相关）。只是近似，不是精确的置信区间。
#   - SAheart 是病例对照样本（样本患病率 34.6%，原书 4.4.2 节给出的人群患病率 5.1%）。决策曲线先把预测概率
#     按样本与人群患病比值（odds）之比平移到人群尺度，再用灵敏度、特异度和人群患病率算净获益；阈值取 0.01–0.20。
#   - 按原书的训练集 / 测试集划分（67 / 30）重做 prostate，只作自检，与原书表 3.3 对照。
suppressMessages({library(glmnet); library(leaps); library(MASS)})
load("../common/data/ElemStatLearn/SAheart.RData")
load("../common/data/ElemStatLearn/prostate.RData")
dir.create("code/data", showWarnings = FALSE)
set.seed(2026)
R <- 20; K <- 10
LMR <- 1e-6      # glmnet 的 lambda.min.ratio：默认 1e-4 时岭回归的 lambda 网格在小惩罚端截断（prostate 上约 85% 选在端点）

make_folds <- function(n, K, strata = NULL) {
  if (is.null(strata)) return(sample(rep_len(1:K, n)))
  f <- integer(n)
  for (s in unique(strata)) { i <- which(strata == s); f[i] <- sample(rep_len(1:K, length(i))) }
  f
}
auc <- function(p, y) { r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
cal_slope_bin <- function(p, y) { p <- pmin(pmax(p, 1e-6), 1 - 1e-6); unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) }
# Nadeau–Bengio 修正的重复交叉验证 t 区间：d 为各折的差（长度 K*R），n_te/n_tr 为测试与训练样本量之比
nb_ci <- function(d, ratio) { J <- length(d); se <- sqrt((1 / J + ratio) * var(d)); mean(d) + c(0, -1, 1) * qt(0.975, J - 1) * se }

# =====================================================================
# 1. SAheart：logistic（全变量）、logistic（AIC 向后删除）、LDA、岭 logistic、lasso logistic
#    变量同原书表 4.2（7 个，不含 adiposity、typea）
# =====================================================================
sa <- SAheart[, c("sbp", "tobacco", "ldl", "famhist", "obesity", "alcohol", "age", "chd")]
X_sa <- model.matrix(chd ~ ., sa)[, -1]; y_sa <- sa$chd; n_sa <- nrow(sa)
sa_models <- c("logit_full", "logit_step", "lda", "ridge", "lasso")
fit_sa <- function(tr, te) {
  d_tr <- sa[tr, ]; d_te <- sa[te, ]; fid <- make_folds(length(tr), 10, y_sa[tr])
  out <- list(); cx <- list()
  g <- glm(chd ~ ., binomial, d_tr)
  out$logit_full <- predict(g, d_te, type = "response")
  gs <- step(g, direction = "backward", trace = 0)
  out$logit_step <- predict(gs, d_te, type = "response"); cx$logit_step <- length(coef(gs)) - 1
  out$lda <- predict(lda(chd ~ ., d_tr), d_te)$posterior[, "1"]
  for (a in c(0, 1)) {
    cv <- cv.glmnet(X_sa[tr, ], y_sa[tr], family = "binomial", alpha = a, foldid = fid, type.measure = "deviance", lambda.min.ratio = LMR)
    nm <- if (a == 0) "ridge" else "lasso"
    out[[nm]] <- as.numeric(predict(cv, X_sa[te, , drop = FALSE], s = "lambda.min", type = "response"))
    out[[paste0(nm, "_1se")]] <- as.numeric(predict(cv, X_sa[te, , drop = FALSE], s = "lambda.1se", type = "response"))
    cx[[paste0(nm, "_edge")]] <- cv$lambda.min == min(cv$lambda)
    if (a == 1) cx$lasso <- sum(coef(cv, s = "lambda.min")[-1] != 0)
  }
  list(pred = out, cx = cx)
}
sa_all <- c(sa_models, "ridge_1se", "lasso_1se")
P_sa <- array(NA, c(n_sa, length(sa_all), R), dimnames = list(NULL, sa_all, NULL))
F_sa <- matrix(NA, n_sa, R); cx_sa <- list()
for (r in 1:R) {
  f <- make_folds(n_sa, K, y_sa); F_sa[, r] <- f
  for (k in 1:K) {
    te <- which(f == k); res <- fit_sa(which(f != k), te)
    for (m in sa_all) P_sa[te, m, r] <- res$pred[[m]]
    cx_sa[[length(cx_sa) + 1]] <- unlist(res$cx)
  }
}
met_sa <- function(p, y) { b <- mean((p - y)^2)
  c(auc = auc(p, y), brier = b, sbrier = 1 - b / (mean(y) * (1 - mean(y))), slope = cal_slope_bin(p, y)) }
rep_sa <- lapply(1:R, function(r) sapply(sa_all, function(m) met_sa(P_sa[, m, r], y_sa)))   # 每次重复：指标 × 模型
pick <- function(L, what) sapply(L, function(M) M[what, ])                                    # 模型 × 重复
fold_auc_diff <- function(m, ref = "logit_full") unlist(lapply(1:R, function(r) sapply(1:K, function(k) {
  i <- F_sa[, r] == k; auc(P_sa[i, m, r], y_sa[i]) - auc(P_sa[i, ref, r], y_sa[i]) })))
ratio_sa <- (n_sa / K) / (n_sa - n_sa / K)
tab_sa <- do.call(rbind, lapply(sa_all, function(m) {
  ci <- if (m == "logit_full") c(0, 0, 0) else nb_ci(fold_auc_diff(m), ratio_sa)
  data.frame(model = m,
             auc = mean(pick(rep_sa, "auc")[m, ]), auc_sd = sd(pick(rep_sa, "auc")[m, ]),
             dauc = ci[1], dauc_lo = ci[2], dauc_hi = ci[3],
             brier = mean(pick(rep_sa, "brier")[m, ]), sbrier = mean(pick(rep_sa, "sbrier")[m, ]),
             slope = mean(pick(rep_sa, "slope")[m, ]), slope_sd = sd(pick(rep_sa, "slope")[m, ]))
}))
write.csv(tab_sa, "code/data/V1_saheart_metrics.csv", row.names = FALSE)
# 校准曲线用：第 1 次重复的样本外预测（单个模型的预测，不是多次重复的平均）
write.csv(data.frame(chd = y_sa, P_sa[, c(sa_models, "ridge_1se"), 1]), "code/data/V1_saheart_pred.csv", row.names = FALSE)

# 决策曲线（病例对照校正）：logit p_pop = logit p - log(样本患病比值 / 人群患病比值)
pi_pop <- 0.051; odds_s <- mean(y_sa) / (1 - mean(y_sa)); shift <- log(odds_s / (pi_pop / (1 - pi_pop)))
thr <- seq(0.01, 0.20, by = 0.005)
nb_cc <- function(p, y, t) { pp <- plogis(qlogis(pmin(pmax(p, 1e-6), 1 - 1e-6)) - shift)
  sapply(t, function(tt) mean(pp[y == 1] >= tt) * pi_pop - mean(pp[y == 0] >= tt) * (1 - pi_pop) * tt / (1 - tt)) }
nb_sa <- data.frame(threshold = thr,
                    sapply(sa_models, function(m) rowMeans(sapply(1:R, function(r) nb_cc(P_sa[, m, r], y_sa, thr)))),
                    treat_all = pi_pop - (1 - pi_pop) * thr / (1 - thr))
write.csv(nb_sa, "code/data/V1_saheart_nb.csv", row.names = FALSE)

cat(sprintf("SAheart：N = %d，chd = 1 有 %d 人（%.1f%%）；变量 %s；%d 次重复 × %d 折\n", n_sa, sum(y_sa), 100 * mean(y_sa),
            paste(names(sa)[1:7], collapse = ", "), R, K))
print(format(tab_sa, digits = 3), row.names = FALSE)
cxs <- do.call(rbind, cx_sa)
cat(sprintf("AIC 向后删除保留的变量数：中位数 %g（%g–%g）；lasso 非零系数：中位数 %g（%g–%g）\n",
            median(cxs[, "logit_step"]), min(cxs[, "logit_step"]), max(cxs[, "logit_step"]),
            median(cxs[, "lasso"]), min(cxs[, "lasso"]), max(cxs[, "lasso"])))
cat(sprintf("lambda.min 落在网格端点的比例：岭 %.2f，lasso %.2f\n", mean(cxs[, "ridge_edge"]), mean(cxs[, "lasso_edge"])))
gs_all <- step(glm(chd ~ ., binomial, sa), direction = "backward", trace = 0)
cat("全数据 AIC 向后删除保留：", paste(names(coef(gs_all))[-1], collapse = ", "), "\n")
cat(sprintf("决策曲线：样本患病比值 %.3f，人群患病比值 %.3f，logit 平移 %.3f；人群尺度上“全部干预”在阈值 0.051 处净获益为 0\n",
            odds_s, pi_pop / (1 - pi_pop), shift))
print(round(nb_sa[round(nb_sa$threshold, 3) %in% c(0.02, 0.05, 0.1, 0.15, 0.2), ], 4), row.names = FALSE)

# =====================================================================
# 2. prostate：最小二乘、最优子集、岭回归、lasso、主成分回归、偏最小二乘（照原书 3.3–3.5 节）
# =====================================================================
pr <- prostate
X_pr <- as.matrix(pr[, 1:8]); y_pr <- pr$lpsa; n_pr <- nrow(pr)
pr_models <- c("ls", "subset", "ridge", "lasso", "pcr", "pls")

# 偏最小二乘，原书算法 3.3；返回标准化尺度上 m = 0..p 的系数矩阵（p × (p+1)）
pls_coef <- function(Xs, y) {
  p <- ncol(Xs); Xm <- Xs; A <- diag(p); beta <- matrix(0, p, p + 1)
  for (m in 1:p) {
    phi <- drop(crossprod(Xm, y)); z <- drop(Xm %*% phi); zz <- sum(z^2)
    if (zz < 1e-12) { beta[, (m + 1):(p + 1)] <- beta[, m]; break }
    theta <- sum(z * y) / zz
    beta[, m + 1] <- beta[, m] + theta * drop(A %*% phi)
    cm <- drop(crossprod(Xm, z)) / zz
    A <- A %*% (diag(p) - outer(phi, cm)); Xm <- Xm - outer(z, cm)
  }
  beta
}
# 主成分回归：返回标准化尺度上 m = 0..p 的系数矩阵
pcr_coef <- function(Xs, y) {
  sv <- svd(Xs); p <- ncol(Xs); beta <- matrix(0, p, p + 1)
  for (m in 1:p) beta[, m + 1] <- beta[, m] + sv$v[, m] * sum(sv$u[, m] * y) / sv$d[m]
  beta
}
subset_coef <- function(X, y) {   # 原始尺度：截距 + 系数，大小 0..p
  rs <- regsubsets(X, y, nvmax = ncol(X), method = "exhaustive")
  lapply(0:ncol(X), function(k) { b <- setNames(numeric(ncol(X) + 1), c("(Intercept)", colnames(X)))
    if (k == 0) b[1] <- mean(y) else { cf <- coef(rs, id = k); b[names(cf)] <- cf }; b })
}
# 按复杂度从简到繁排列的预测矩阵（列 = 复杂度 0..p）
path_predict <- function(method, Xtr, ytr, Xte) {
  if (method == "subset") { bl <- subset_coef(Xtr, ytr); return(sapply(bl, function(b) drop(cbind(1, Xte) %*% b))) }
  mu <- colMeans(Xtr); s <- apply(Xtr, 2, sd)
  Xs <- scale(Xtr, mu, s); Xn <- scale(Xte, mu, s); yc <- ytr - mean(ytr)
  beta <- if (method == "pcr") pcr_coef(Xs, yc) else pls_coef(Xs, yc)
  mean(ytr) + Xn %*% beta
}
# 内层交叉验证选复杂度：误差最小与一倍标准误规则（折均误差按折大小加权，标准误同 glmnet 的算法）
fit_path_cv <- function(method, Xtr, ytr, Xte, fid) {
  Kf <- max(fid); w <- tabulate(fid, Kf)
  err <- sapply(1:Kf, function(k) { a <- fid != k
    colMeans((ytr[!a] - path_predict(method, Xtr[a, ], ytr[a], Xtr[!a, , drop = FALSE]))^2) })
  cvm <- drop(err %*% w) / sum(w)
  cvse <- sqrt(colSums(w * t((err - cvm)^2)) / sum(w) / (Kf - 1))
  i_min <- which.min(cvm); i_1se <- which(cvm <= cvm[i_min] + cvse[i_min])[1]
  P <- path_predict(method, Xtr, ytr, Xte)
  list(min = P[, i_min], se = P[, i_1se], cx_min = i_min - 1, cx_se = i_1se - 1)
}
fit_pr <- function(tr, te) {
  Xtr <- X_pr[tr, ]; ytr <- y_pr[tr]; Xte <- X_pr[te, , drop = FALSE]; fid <- make_folds(length(tr), 10)
  out <- list(); cx <- list()
  out$ls <- out$ls_1se <- drop(cbind(1, Xte) %*% coef(lm(ytr ~ Xtr)))
  for (m in c("subset", "pcr", "pls")) {
    f <- fit_path_cv(m, Xtr, ytr, Xte, fid)
    out[[m]] <- f$min; out[[paste0(m, "_1se")]] <- f$se; cx[[m]] <- f$cx_min; cx[[paste0(m, "_1se")]] <- f$cx_se
  }
  for (a in c(0, 1)) {
    cv <- cv.glmnet(Xtr, ytr, alpha = a, foldid = fid, lambda.min.ratio = LMR)
    nm <- if (a == 0) "ridge" else "lasso"
    out[[nm]] <- as.numeric(predict(cv, Xte, s = "lambda.min")); out[[paste0(nm, "_1se")]] <- as.numeric(predict(cv, Xte, s = "lambda.1se"))
    cx[[paste0(nm, "_edge")]] <- cv$lambda.min == min(cv$lambda)
    if (a == 1) { cx$lasso <- sum(coef(cv, s = "lambda.min")[-1] != 0); cx$lasso_1se <- sum(coef(cv, s = "lambda.1se")[-1] != 0) }
  }
  list(pred = out, cx = cx)
}
pr_all <- c(pr_models, paste0(pr_models, "_1se"))
P_pr <- array(NA, c(n_pr, length(pr_all), R), dimnames = list(NULL, pr_all, NULL))
F_pr <- matrix(NA, n_pr, R); cx_pr <- list()
for (r in 1:R) {
  f <- make_folds(n_pr, K); F_pr[, r] <- f
  for (k in 1:K) {
    te <- which(f == k); res <- fit_pr(which(f != k), te)
    for (m in pr_all) P_pr[te, m, r] <- res$pred[[m]]
    cx_pr[[length(cx_pr) + 1]] <- unlist(res$cx)
  }
}
met_pr <- function(p, y) c(mse = mean((y - p)^2), r2 = 1 - mean((y - p)^2) / mean((y - mean(y))^2), slope = unname(coef(lm(y ~ p))[2]))
rep_pr <- lapply(1:R, function(r) sapply(pr_all, function(m) met_pr(P_pr[, m, r], y_pr)))
fold_mse_diff <- function(m, ref = "ls") unlist(lapply(1:R, function(r) sapply(1:K, function(k) {
  i <- F_pr[, r] == k; mean((y_pr[i] - P_pr[i, m, r])^2) - mean((y_pr[i] - P_pr[i, ref, r])^2) })))
ratio_pr <- (n_pr / K) / (n_pr - n_pr / K)
cxp <- do.call(rbind, cx_pr)
cxs_txt <- function(col) if (col %in% colnames(cxp)) sprintf("%g（%g--%g）", median(cxp[, col]), min(cxp[, col]), max(cxp[, col])) else ""
tab_pr <- do.call(rbind, lapply(pr_models, function(m) {
  m1 <- paste0(m, "_1se")
  ci <- if (m == "ls") c(0, 0, 0) else nb_ci(fold_mse_diff(m), ratio_pr)
  ci1 <- if (m == "ls") c(0, 0, 0) else nb_ci(fold_mse_diff(m1), ratio_pr)
  data.frame(model = m, cx = if (m == "ls") "8" else cxs_txt(m), cx_1se = if (m == "ls") "8" else cxs_txt(m1),
             mse = mean(pick(rep_pr, "mse")[m, ]), mse_sd = sd(pick(rep_pr, "mse")[m, ]),
             dmse = ci[1], dmse_lo = ci[2], dmse_hi = ci[3],
             r2 = mean(pick(rep_pr, "r2")[m, ]), slope = mean(pick(rep_pr, "slope")[m, ]), slope_sd = sd(pick(rep_pr, "slope")[m, ]),
             mse_1se = mean(pick(rep_pr, "mse")[m1, ]), dmse_1se = ci1[1], dmse_1se_lo = ci1[2], dmse_1se_hi = ci1[3],
             slope_1se = mean(pick(rep_pr, "slope")[m1, ]))
}))
write.csv(tab_pr, "code/data/V1_prostate_metrics.csv", row.names = FALSE)

cat(sprintf("\nprostate：N = %d，lpsa 方差 %.3f；%d 次重复 × %d 折\n", n_pr, mean((y_pr - mean(y_pr))^2), R, K))
print(format(tab_pr, digits = 3), row.names = FALSE)
cat(sprintf("lambda.min 落在网格端点的比例：岭 %.2f，lasso %.2f\n", mean(cxp[, "ridge_edge"]), mean(cxp[, "lasso_edge"])))

# 自检 1：原书划分（训练 67、测试 30），一倍标准误规则，对照表 3.3（内层分折随机，复杂度可能与原书不同）
tr <- which(pr$train); te <- which(!pr$train)
bk <- fit_pr(tr, te)
book <- c(ls = 0.521, subset = 0.492, ridge = 0.492, lasso = 0.479, pcr = 0.449, pls = 0.528)
cat("\n自检：原书划分上的测试 MSE（一倍标准误规则）与原书表 3.3\n")
print(round(rbind(本讲义 = sapply(pr_models, function(m) mean((y_pr[te] - bk$pred[[paste0(m, "_1se")]])^2)), 原书 = book[pr_models]), 3))
cat("所选复杂度：", paste(names(unlist(bk$cx)), unlist(bk$cx), collapse = "；"), "\n")
# 自检 2：PLS、PCR 取满 p 个成分都应等于最小二乘
Xs <- scale(X_pr[tr, ]); yc <- y_pr[tr] - mean(y_pr[tr])
b_ls <- coef(lm(yc ~ Xs - 1))
cat(sprintf("自检：PLS(m = p) 与最小二乘系数最大差 %.2e；PCR(m = p) %.2e\n",
            max(abs(pls_coef(Xs, yc)[, 9] - b_ls)), max(abs(pcr_coef(Xs, yc)[, 9] - b_ls))))
