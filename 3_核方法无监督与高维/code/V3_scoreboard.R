# V3 记分牌（第三版）：卷三的核方法（第 12 章）、高维方法（第 18 章）与聚类（第 14 章）。
# 运行：在卷三目录下 OMP_NUM_THREADS=1 taskpolicy -b Rscript code/V3_scoreboard.R > code/V3_scoreboard.out
#   环境变量 V3_PART=lowdim|singh|nci 只跑一部分（默认全跑），V3_PILOT=1 只跑 2 次重复。3 核并行。
#
# 一、低维续赛（SAheart、prostate）：分折与卷二记分牌完全相同（同种子、同顺序生成，开头自检参照模型的结果与卷二逐位一致），
#     所以本卷的新方法可以和卷二各方法配对比较。20 次重复的 10 折交叉验证；调参只在外层训练折内部做（内层 10 折）。
#     - SAheart：logistic（参照）；线性核 SVM、Gaussian 核 SVM（概率用 Platt 缩放）；Gaussian 核 logistic 回归（KLR）。
#       SVM 的 (C, gamma) 和 Platt 参数都来自同一次内层交叉验证：对每组参数，把内层 10 折的样本外决策值拼起来拟合 Platt 的 logistic（用 Platt 的平滑目标），
#       取其偏差最小的一组；最后在整个训练折上拟合 SVM，用这组 Platt 系数把测试折的决策值变成概率。
#       KLR：对训练折的核矩阵做特征分解 K = U L U'，令 Z = U L^{1/2}（舍去小于最大特征值 1e-6 倍的方向），
#       在 Z 上做岭 logistic（glmnet，alpha = 0，不再标准化），即罚 alpha' K alpha 的核 logistic 回归（12.3.3 节）；
#       测试点 z(x) = k(x)' U L^{-1/2}（训练点上与 Z 相同）。gamma 与 lambda 按内层交叉验证偏差选。
#     - prostate：最小二乘（参照）；Gaussian 核 SVR（epsilon = 0.1，约为 lpsa 标准差的 0.09 倍；C、gamma 按内层交叉验证 MSE 选）；
#       Gaussian 核岭回归（截距不受罚；gamma、lambda 同样选）。
#     - 预测变量在训练折内标准化（SVM 不是尺度不变的，见 12.3.1 节补充框），测试折用训练折的均值和标准差。
# 二、高维有监督（singh2002：前列腺癌基因表达，102 例 × 6033 个基因，CASI 第 15 章与本卷 C12 的例子；R 包 sda）：
#     20 次重复的分层 5 折（每个测试折约 20 例），内层分层 5 折调参。基因在训练折内标准化。
#     岭 logistic（参照；用 18.3.5 节的 SVD 捷径：X = U D V'，在 UD 上拟合，与在 X 上拟合等价）、lasso 与弹性网 logistic（alpha = 1、0.5）、
#     最近收缩质心（18.2 节，pamr，阈值按内层交叉验证误分类率最小、并列取最大阈值）与阈值 0 时的对角 LDA（pamr 默认分母为 s_j + s_0）、
#     线性核与 Gaussian 核 SVM（在 UD 上拟合，另补一列测试点在训练样本张成空间之外的长度，内积与距离都与原空间相同；Platt 同上）、随机森林（ranger，500 棵）、监督主成分（18.6 节：按训练折 t 统计量取前 m 个基因，取第一主成分做 logistic，m 按内层偏差选）。
#     另：各方法在 100 个训练折上选出的基因集合的稳定性（Nogueira 等 2018 的指数），并以训练折上 BH（q = 0.1，双侧 t 检验）选出的基因作对照。
#     错误做法对照（不参与比较）：把标签随机置换后，先用全部样本的 t 统计量挑前 50 个基因、再做交叉验证（7.10.2 节）；与在每个（内层）训练折内
#     重新挑基因对比。校准斜率在样本外预测完全分开两类时记为缺失；表中用 20 次重复的中位数。
# 三、无监督（nci：64 株细胞系 × 6830 个基因，第 14 章）：固定 K = 8，比较 K 均值、PCA 前 10 维上的 K 均值、Ward 法、全连接（欧氏距离）、
#     平均连接（相关距离）。指标：与 8 个主要类别（每类至少 5 株，共 57 株）的调整 Rand 指数；80% 子抽样 100 次的稳定性（子样本聚类与全样本聚类在
#     子样本上的调整 Rand 指数的平均）；平均轮廓宽度。零数据：与 nci 有相同主成分方差、但只有一个正态峰的模拟数据（20 份），算同样的稳定性和轮廓宽度。
#     另查两对技术重复（K562A/B-repro、MCF7A/D-repro）是否分在同一类。
suppressMessages({library(e1071); library(glmnet); library(pamr); library(ranger); library(cluster); library(parallel)})
load("../common/data/ElemStatLearn/SAheart.RData")
load("../common/data/ElemStatLearn/prostate.RData")
load("../common/data/ElemStatLearn/nci.RData")
data(singh2002, package = "sda")
dir.create("code/data", showWarnings = FALSE)
PART <- Sys.getenv("V3_PART", "all"); PILOT <- Sys.getenv("V3_PILOT") == "1"
R <- if (PILOT) 2 else 20; NC <- 3; tag <- if (PILOT) "_pilot" else ""
RNGkind("L'Ecuyer-CMRG"); set.seed(2026)

make_folds <- function(n, K, strata = NULL) {
  if (is.null(strata)) return(sample(rep_len(1:K, n)))
  f <- integer(n)
  for (s in unique(strata)) { i <- which(strata == s); f[i] <- sample(rep_len(1:K, length(i))) }
  f
}
auc <- function(p, y) { r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
cal_slope_bin <- function(p, y, eps = 1e-3) {
  if (sd(p) < 1e-8) return(NA_real_)
  if (max(p[y == 0]) < min(p[y == 1])) return(NA_real_)     # 完全分开时斜率的极大似然估计不存在
  p <- pmin(pmax(p, eps), 1 - eps); unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) }
nb_ci <- function(d, ratio) { J <- length(d); se <- sqrt((1 / J + ratio) * var(d)); mean(d) + c(0, -1, 1) * qt(0.975, J - 1) * se }
pick <- function(L, what) sapply(L, function(M) M[what, ])
f3g <- function(v) trimws(formatC(v, digits = 3, format = "fg"))
cx_txt <- function(M, col) if (col %in% colnames(M)) sprintf("%s（%s--%s）", f3g(median(M[, col])), f3g(min(M[, col])), f3g(max(M[, col]))) else ""
std <- function(Xtr, Xte) { m <- colMeans(Xtr); s <- apply(Xtr, 2, sd); s[s < 1e-12] <- 1
  list(tr = scale(Xtr, m, s), te = scale(Xte, m, s)) }
sqd <- function(A, B) pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B), 0)
rbf <- function(A, B, gamma) exp(-gamma * sqd(A, B))

# 同种子、同顺序生成分折：SAheart、prostate 两套与卷二相同（卷二先生成 SAheart 的 20 套，跑完 SAheart 才生成 prostate 的；中间没有用到随机数）
sa <- SAheart[, c("sbp", "tobacco", "ldl", "famhist", "obesity", "alcohol", "age", "chd")]
y_sa <- sa$chd; n_sa <- nrow(sa); X_sa <- model.matrix(chd ~ ., sa)[, -1]
pr <- prostate[, 1:9]; y_pr <- pr$lpsa; n_pr <- nrow(pr); X_pr <- as.matrix(pr[, 1:8])
F_sa <- sapply(1:20, function(r) make_folds(n_sa, 10, y_sa))
F_pr <- sapply(1:20, function(r) make_folds(n_pr, 10))
x_sg <- singh2002$x; colnames(x_sg) <- paste0("g", seq_len(ncol(x_sg)))   # ranger 要求有列名
y_sg <- as.integer(singh2002$y == "cancer"); n_sg <- nrow(x_sg)
set.seed(2027); F_sg <- sapply(1:20, function(r) make_folds(n_sg, 5, y_sg))

run_rep <- function(r, Fm, n, models, fitter) {
  set.seed(1000 + r)
  K <- max(Fm[, r]); P <- matrix(NA, n, length(models), dimnames = list(NULL, models)); cxl <- list(); sel <- list(); par <- list()
  for (k in 1:K) {
    te <- which(Fm[, r] == k); res <- fitter(which(Fm[, r] != k), te)
    for (m in models) P[te, m] <- res$pred[[m]]
    cxl[[k]] <- unlist(res$cx); sel[[k]] <- res$sel; par[[k]] <- unlist(res$par)
  }
  list(P = P, cx = do.call(rbind, cxl), sel = sel, par = do.call(rbind, par))
}
collect <- function(res) { stopifnot(!sapply(res, inherits, "try-error"), !sapply(res, is.null))
  P <- simplify2array(lapply(res, `[[`, "P")); stopifnot(!anyNA(P)); P }

# ---------- SVM：决策值的符号统一为“正 = 类 1”；Platt 参数与 (C, gamma) 来自同一次内层交叉验证 ----------
svm_dv <- function(fit, X) { d <- attr(predict(fit, X, decision.values = TRUE), "decision.values")
  stopifnot(colnames(d)[1] %in% c("1/0", "0/1")); (if (colnames(d)[1] == "1/0") 1 else -1) * as.numeric(d) }
svm_platt <- function(X, y, Xte, fid, grid, kernel) {
  best <- NULL
  for (g in seq_len(nrow(grid))) {
    dv <- numeric(length(y))
    for (k in 1:max(fid)) { a <- fid != k
      f <- svm(X[a, , drop = FALSE], factor(y[a], levels = 0:1), kernel = kernel, cost = grid$cost[g], gamma = grid$gamma[g], scale = FALSE)
      dv[!a] <- svm_dv(f, X[!a, , drop = FALSE]) }
    if (sd(dv) < 1e-10) next                                # 决策值是常数：这组参数不可用
    ys <- ifelse(y == 1, (sum(y) + 1) / (sum(y) + 2), 1 / (sum(1 - y) + 2))   # Platt（1999）的平滑目标
    cf <- coef(suppressWarnings(glm(ys ~ dv, family = quasibinomial)))
    if (!is.finite(cf[2]) || cf[2] <= 0) next
    pp <- pmin(pmax(plogis(cf[1] + cf[2] * dv), 1e-12), 1 - 1e-12); dev <- -2 * sum(y * log(pp) + (1 - y) * log(1 - pp))
    if (is.null(best) || dev < best$dev) best <- list(g = g, dev = dev, cf = cf)
  }
  stopifnot(!is.null(best))
  f <- svm(X, factor(y, levels = 0:1), kernel = kernel, cost = grid$cost[best$g], gamma = grid$gamma[best$g], scale = FALSE)
  list(pred = as.numeric(plogis(best$cf[1] + best$cf[2] * svm_dv(f, Xte))), nsv = f$tot.nSV,
       cost = grid$cost[best$g], gamma = grid$gamma[best$g], platt_b = unname(best$cf[2]))
}
# ---------- 核 logistic 回归：Z = U L^{1/2} 上的岭 logistic ----------
klr <- function(X, y, Xte, fid, gammas) {
  best <- NULL
  for (gm in gammas) {
    e <- eigen(rbf(X, X, gm), symmetric = TRUE); keep <- e$values > 1e-6 * e$values[1]
    U <- e$vectors[, keep, drop = FALSE]; L <- e$values[keep]
    cv <- cv.glmnet(U %*% diag(sqrt(L), length(L)), y, family = "binomial", alpha = 0, standardize = FALSE, foldid = fid, type.measure = "deviance",
                    lambda.min.ratio = 1e-7, nlambda = 120)
    if (is.null(best) || min(cv$cvm) < best$m) best <- list(m = min(cv$cvm), gm = gm, cv = cv, U = U, L = L)
  }
  th <- as.numeric(as.matrix(coef(best$cv, s = "lambda.min")))
  Zte <- rbf(Xte, X, best$gm) %*% best$U %*% diag(1 / sqrt(best$L), length(best$L))
  list(pred = as.numeric(plogis(th[1] + Zte %*% th[-1])), gamma = best$gm, rank = length(best$L),
       edge = as.numeric(best$cv$lambda.min == min(best$cv$lambda)))
}

# =====================================================================
# 一、低维续赛
# =====================================================================
if (PART %in% c("all", "lowdim")) {
  # 自检：参照模型与卷二逐位一致
  v2s <- read.csv("../2_非线性方法与集成/code/data/V2_saheart_pred.csv"); p1 <- numeric(n_sa)
  for (k in 1:10) { te <- F_sa[, 1] == k; p1[te] <- predict(glm(chd ~ ., binomial, sa[!te, ]), sa[te, ], type = "response") }
  stopifnot(max(abs(p1 - v2s$logit)) < 1e-10)
  cat("自检：SAheart 第 1 次重复的 logistic 预测与卷二记分牌一致（最大差", signif(max(abs(p1 - v2s$logit)), 2), "）\n")

  G_LIN <- data.frame(cost = 10^(-3:1), gamma = 1)
  GAMMAS <- c(0.001, 0.003, 0.01, 0.03, 0.1, 0.3)       # 7 个标准化变量；gamma = 1/7 是 e1071 的默认
  G_RBF <- expand.grid(cost = 10^(-1:2), gamma = GAMMAS)
  sa_models <- c("logit", "svm_lin", "svm_rbf", "klr")
  fit_sa <- function(tr, te) {
    fid <- make_folds(length(tr), 10, y_sa[tr]); s <- std(X_sa[tr, ], X_sa[te, ]); ytr <- y_sa[tr]
    out <- list(); cx <- list(); par <- list()
    out$logit <- predict(glm(chd ~ ., binomial, sa[tr, ]), sa[te, ], type = "response")
    a <- svm_platt(s$tr, ytr, s$te, fid, G_LIN, "linear"); out$svm_lin <- a$pred; cx$svm_lin <- a$nsv
    par$lin_cost <- a$cost; par$lin_b <- a$platt_b
    b <- svm_platt(s$tr, ytr, s$te, fid, G_RBF, "radial"); out$svm_rbf <- b$pred; cx$svm_rbf <- b$nsv
    par$rbf_cost <- b$cost; par$rbf_gamma <- b$gamma; par$rbf_b <- b$platt_b
    k <- klr(s$tr, ytr, s$te, fid, GAMMAS); out$klr <- k$pred; par$klr_gamma <- k$gamma; par$klr_rank <- k$rank; par$klr_lam_edge <- k$edge
    list(pred = out, cx = cx, par = par)
  }
  t0 <- Sys.time()
  res_sa <- mclapply(1:R, run_rep, Fm = F_sa, n = n_sa, models = sa_models, fitter = fit_sa, mc.cores = NC, mc.set.seed = FALSE)
  P_sa <- collect(res_sa); cxs <- do.call(rbind, lapply(res_sa, `[[`, "cx")); pas <- do.call(rbind, lapply(res_sa, `[[`, "par"))
  cat(sprintf("SAheart 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  met_sa <- function(p, y) { b <- mean((p - y)^2)
    c(auc = auc(p, y), brier = b, sbrier = 1 - b / (mean(y) * (1 - mean(y))), slope = cal_slope_bin(p, y), slope6 = cal_slope_bin(p, y, 1e-6)) }
  rep_sa <- lapply(1:R, function(r) sapply(sa_models, function(m) met_sa(P_sa[, m, r], y_sa)))
  fold_diff <- function(P, Fm, y, m, ref, what) unlist(lapply(1:R, function(r) sapply(1:max(Fm[, r]), function(k) {
    i <- Fm[, r] == k
    if (what == "auc") auc(P[i, m, r], y[i]) - auc(P[i, ref, r], y[i]) else mean((P[i, m, r] - y[i])^2) - mean((P[i, ref, r] - y[i])^2) })))
  bin_table <- function(P, Fm, y, models, ref, rep_m, cxm, ratio) do.call(rbind, lapply(models, function(m) {
    ci <- if (m == ref) c(0, 0, 0) else nb_ci(fold_diff(P, Fm, y, m, ref, "auc"), ratio)
    cb <- if (m == ref) c(0, 0, 0) else nb_ci(fold_diff(P, Fm, y, m, ref, "brier"), ratio)
    data.frame(model = m, cx = cx_txt(cxm, m),
               auc = mean(pick(rep_m, "auc")[m, ]), auc_sd = sd(pick(rep_m, "auc")[m, ]),
               dauc = ci[1], dauc_lo = ci[2], dauc_hi = ci[3],
               brier = mean(pick(rep_m, "brier")[m, ]), dbrier = cb[1], dbrier_lo = cb[2], dbrier_hi = cb[3],
               sbrier = mean(pick(rep_m, "sbrier")[m, ]),
               slope = mean(pick(rep_m, "slope")[m, ], na.rm = TRUE), slope_sd = sd(pick(rep_m, "slope")[m, ], na.rm = TRUE),
               slope_e6 = mean(pick(rep_m, "slope6")[m, ], na.rm = TRUE), slope_nrep = sum(!is.na(pick(rep_m, "slope")[m, ])))
  }))
  tab_sa <- bin_table(P_sa, F_sa[, 1:R, drop = FALSE], y_sa, sa_models, "logit", rep_sa, cxs, 1 / 9)
  write.csv(tab_sa, sprintf("code/data/V3_saheart_metrics%s.csv", tag), row.names = FALSE)
  write.csv(data.frame(chd = y_sa, P_sa[, , 1]), sprintf("code/data/V3_saheart_pred%s.csv", tag), row.names = FALSE)
  cat(sprintf("SAheart：%d 次重复 × 10 折；cx 为支持向量个数\n", R)); print(format(tab_sa, digits = 3), row.names = FALSE)
  cat("线性 SVM 选到的 C："); print(table(pas[, "lin_cost"]))
  cat("Gaussian 核 SVM 选到的 (C, gamma)："); print(table(paste(pas[, "rbf_cost"], pas[, "rbf_gamma"])))
  cat("KLR 选到的 gamma："); print(table(pas[, "klr_gamma"])); cat("KLR 保留的维数：", f3g(range(pas[, "klr_rank"])), "；lambda 落在路径最小端的比例：", mean(pas[, "klr_lam_edge"]), "\n")
  cat(sprintf("Platt 斜率 b（应为正）：线性 %s，Gaussian %s\n", f3g(min(pas[, "lin_b"])), f3g(min(pas[, "rbf_b"]))))
  stopifnot(all(pas[, c("lin_b", "rbf_b")] > 0))

  # prostate
  G_SVR <- expand.grid(cost = 10^(-1:2), gamma = c(0.001, 0.003, 0.01, 0.03, 0.1, 0.3))
  KRR_G <- c(0.001, 0.003, 0.01, 0.03, 0.1, 0.3); KRR_L <- 10^seq(-3, 1, 0.5)
  krr_pred <- function(X, y, Xte, gm, lams) {          # 返回 nrow(Xte) × length(lams)；截距不受罚：b = 1'(K + lI)^{-1}y / 1'(K + lI)^{-1}1
    e <- eigen(rbf(X, X, gm), symmetric = TRUE); u1 <- colSums(e$vectors); uy <- crossprod(e$vectors, y); Kte <- rbf(Xte, X, gm)
    sapply(lams, function(l) { d <- 1 / (pmax(e$values, 0) + l); b0 <- sum(u1 * uy * d) / sum(u1^2 * d)
      b0 + Kte %*% (e$vectors %*% (d * (uy - b0 * u1))) }) }
  pr_models <- c("ls", "svr", "krr")
  fit_pr <- function(tr, te) {
    fid <- make_folds(length(tr), 10); s <- std(X_pr[tr, ], X_pr[te, ]); ytr <- y_pr[tr]
    out <- list(); cx <- list(); par <- list()
    out$ls <- predict(lm(lpsa ~ ., pr[tr, ]), pr[te, ])
    cvm <- sapply(seq_len(nrow(G_SVR)), function(g) sum(sapply(1:10, function(k) { a <- fid != k
      f <- svm(s$tr[a, ], ytr[a], type = "eps-regression", kernel = "radial", cost = G_SVR$cost[g], gamma = G_SVR$gamma[g], epsilon = 0.1, scale = FALSE)
      sum((ytr[!a] - predict(f, s$tr[!a, , drop = FALSE]))^2) })))
    g <- which.min(cvm)
    f <- svm(s$tr, ytr, type = "eps-regression", kernel = "radial", cost = G_SVR$cost[g], gamma = G_SVR$gamma[g], epsilon = 0.1, scale = FALSE)
    out$svr <- as.numeric(predict(f, s$te)); cx$svr <- f$tot.nSV; par$svr_cost <- G_SVR$cost[g]; par$svr_gamma <- G_SVR$gamma[g]
    E <- sapply(KRR_G, function(gm) rowSums(sapply(1:10, function(k) { a <- fid != k
      colSums((ytr[!a] - krr_pred(s$tr[a, ], ytr[a], s$tr[!a, , drop = FALSE], gm, KRR_L))^2) })))   # length(KRR_L) × length(KRR_G)
    ij <- arrayInd(which.min(E), dim(E))
    out$krr <- as.numeric(krr_pred(s$tr, ytr, s$te, KRR_G[ij[2]], KRR_L[ij[1]])); par$krr_gamma <- KRR_G[ij[2]]; par$krr_lambda <- KRR_L[ij[1]]
    list(pred = out, cx = cx, par = par)
  }
  t0 <- Sys.time()
  res_pr <- mclapply(1:R, run_rep, Fm = F_pr, n = n_pr, models = pr_models, fitter = fit_pr, mc.cores = NC, mc.set.seed = FALSE)
  P_pr <- collect(res_pr); cxp <- do.call(rbind, lapply(res_pr, `[[`, "cx")); pap <- do.call(rbind, lapply(res_pr, `[[`, "par"))
  cat(sprintf("\nprostate 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  met_pr <- function(p, y) c(mse = mean((y - p)^2), r2 = 1 - mean((y - p)^2) / mean((y - mean(y))^2),
                             slope = if (sd(p) < 1e-8) NA_real_ else unname(coef(lm(y ~ p))[2]))
  rep_pr <- lapply(1:R, function(r) sapply(pr_models, function(m) met_pr(P_pr[, m, r], y_pr)))
  stopifnot(abs(mean(pick(rep_pr, "mse")["ls", ]) - if (PILOT) mean(pick(rep_pr, "mse")["ls", ]) else 0.5461146) < 1e-6)
  fold_mse_diff <- function(m, ref = "ls") unlist(lapply(1:R, function(r) sapply(1:10, function(k) {
    i <- F_pr[, r] == k; mean((y_pr[i] - P_pr[i, m, r])^2) - mean((y_pr[i] - P_pr[i, ref, r])^2) })))
  tab_pr <- do.call(rbind, lapply(pr_models, function(m) {
    ci <- if (m == "ls") c(0, 0, 0) else nb_ci(fold_mse_diff(m), 1 / 9)
    data.frame(model = m, cx = if (m == "ls") "8" else cx_txt(cxp, m),
               mse = mean(pick(rep_pr, "mse")[m, ]), mse_sd = sd(pick(rep_pr, "mse")[m, ]),
               dmse = ci[1], dmse_lo = ci[2], dmse_hi = ci[3],
               r2 = mean(pick(rep_pr, "r2")[m, ]), slope = mean(pick(rep_pr, "slope")[m, ], na.rm = TRUE), slope_sd = sd(pick(rep_pr, "slope")[m, ], na.rm = TRUE),
               slope_nrep = sum(!is.na(pick(rep_pr, "slope")[m, ])))
  }))
  write.csv(tab_pr, sprintf("code/data/V3_prostate_metrics%s.csv", tag), row.names = FALSE)
  cat(sprintf("prostate：%d 次重复 × 10 折（最小二乘 MSE 与卷二相同）；cx 为支持向量个数\n", R)); print(format(tab_pr, digits = 3), row.names = FALSE)
  cat("SVR 选到的 (C, gamma)："); print(table(paste(pap[, "svr_cost"], pap[, "svr_gamma"])))
  cat("核岭回归选到的 (gamma, lambda)："); print(table(paste(pap[, "krr_gamma"], pap[, "krr_lambda"])))
}

# =====================================================================
# 二、高维有监督：singh2002
# =====================================================================
tstat <- function(X, y) { a <- X[y == 1, , drop = FALSE]; b <- X[y == 0, , drop = FALSE]; na <- nrow(a); nb <- nrow(b)
  sp <- sqrt(((na - 1) * apply(a, 2, var) + (nb - 1) * apply(b, 2, var)) / (na + nb - 2))
  (colMeans(a) - colMeans(b)) / (sp * sqrt(1 / na + 1 / nb)) }
spc_fit <- function(X, y, Xte, m) {                     # 监督主成分：前 m 个 |t| 最大的基因的第一主成分，再做 logistic
  j <- order(-abs(tstat(X, y)))[1:m]; mu <- colMeans(X[, j, drop = FALSE])
  v <- svd(sweep(X[, j, drop = FALSE], 2, mu), nu = 0, nv = 1)$v
  s_tr <- sweep(X[, j, drop = FALSE], 2, mu) %*% v; s_te <- sweep(Xte[, j, drop = FALSE], 2, mu) %*% v
  g <- suppressWarnings(glm(y ~ s, family = binomial, data = data.frame(y = y, s = as.numeric(s_tr))))
  as.numeric(predict(g, data.frame(s = as.numeric(s_te)), type = "response")) }
SPC_M <- c(10, 30, 100, 300, 1000)
sg_models <- c("ridge", "lasso", "enet", "nsc", "dlda", "svm_lin", "svm_rbf", "rf", "spc")
fit_sg <- function(tr, te) {
  ytr <- y_sg[tr]; fid <- make_folds(length(tr), 5, ytr); s <- std(x_sg[tr, ], x_sg[te, ])
  out <- list(); cx <- list(); sel <- list(); par <- list(); p <- ncol(x_sg)
  sv <- svd(s$tr); Z <- sv$u %*% diag(sv$d); Zte <- s$te %*% sv$v       # 18.3.5 节：只在 N 维的 UD 上拟合
  # 测试点在训练样本张成的空间之外还有一个分量：内积不受影响（岭、线性核），欧氏距离要加上它（Gaussian 核），所以补一列
  Za <- cbind(Z, 0); Zta <- cbind(Zte, sqrt(pmax(rowSums(s$te^2) - rowSums(Zte^2), 0)))
  cv <- cv.glmnet(Z, ytr, family = "binomial", alpha = 0, standardize = FALSE, foldid = fid, type.measure = "deviance", lambda.min.ratio = 1e-5)
  out$ridge <- as.numeric(predict(cv, Zte, s = "lambda.min", type = "response")); par$ridge_edge <- as.numeric(cv$lambda.min == min(cv$lambda))
  for (a in c(1, 0.5)) {
    nm <- if (a == 1) "lasso" else "enet"
    cv <- cv.glmnet(s$tr, ytr, family = "binomial", alpha = a, standardize = FALSE, foldid = fid, type.measure = "deviance", lambda.min.ratio = 1e-6)
    out[[nm]] <- as.numeric(predict(cv, s$te, s = "lambda.min", type = "response")); par[[paste0(nm, "_edge")]] <- as.numeric(cv$lambda.min == min(cv$lambda))
    b <- as.numeric(as.matrix(coef(cv, s = "lambda.min")))[-1]; cx[[nm]] <- sum(b != 0); sel[[nm]] <- which(b != 0)
  }
  d <- list(x = t(x_sg[tr, ]), y = factor(ytr, levels = 0:1))
  invisible(capture.output({ f <- pamr.train(d); cvp <- pamr.cv(f, d, folds = split(seq_along(ytr), fid)) }))
  th <- cvp$threshold[max(which(cvp$error == min(cvp$error)))]
  invisible(capture.output({
    out$nsc <- as.numeric(pamr.predict(f, t(x_sg[te, ]), threshold = th, type = "posterior")[, "1"])
    out$dlda <- as.numeric(pamr.predict(f, t(x_sg[te, ]), threshold = 0, type = "posterior")[, "1"])
    nz <- pamr.predict(f, t(x_sg[te, ]), threshold = th, type = "nonzero") }))
  cx$nsc <- length(nz); sel$nsc <- as.integer(nz); par$nsc_th <- th
  a <- svm_platt(Za, ytr, Zta, fid, data.frame(cost = 10^(-6:0), gamma = 1), "linear"); out$svm_lin <- a$pred; par$lin_cost <- a$cost; par$lin_b <- a$platt_b
  md <- median(sqd(Z, Z)[upper.tri(diag(length(ytr)))])
  b <- svm_platt(Za, ytr, Zta, fid, expand.grid(cost = c(0.1, 1, 10, 100), gamma = c(1 / 64, 1 / 16, 1 / 4, 1, 4) / md), "radial"); out$svm_rbf <- b$pred
  par$rbf_cost <- b$cost; par$rbf_gamma_md <- b$gamma * md; par$rbf_b <- b$platt_b
  out$rf <- predict(ranger(x = x_sg[tr, ], y = factor(ytr, levels = 0:1), num.trees = 500, probability = TRUE, num.threads = 1),
                    data = x_sg[te, ], num.threads = 1)$predictions[, "1"]
  dev <- sapply(SPC_M, function(m) { pp <- numeric(length(ytr))
    for (k in 1:5) { a <- fid != k; pp[!a] <- spc_fit(s$tr[a, ], ytr[a], s$tr[!a, , drop = FALSE], m) }
    pp <- pmin(pmax(pp, 1e-6), 1 - 1e-6); -2 * sum(ytr * log(pp) + (1 - ytr) * log(1 - pp)) })
  m <- SPC_M[which.min(dev)]; out$spc <- spc_fit(s$tr, ytr, s$te, m); cx$spc <- m
  tt <- tstat(s$tr, ytr); pv <- 2 * pt(-abs(tt), length(ytr) - 2); sel$bh <- which(p.adjust(pv, "BH") <= 0.1)
  list(pred = out, cx = cx, sel = sel, par = par)
}
nogueira <- function(S, p) {                            # S：选出的下标集合的列表；Nogueira、Sechidis、Brown（2018，JMLR 18:1–54）的稳定性指数
  M <- length(S); Z <- matrix(0, M, p); for (i in 1:M) Z[i, S[[i]]] <- 1
  ph <- colMeans(Z); kb <- mean(rowSums(Z)); if (kb == 0 || kb == p) return(NA_real_)
  1 - mean(M / (M - 1) * ph * (1 - ph)) / (kb / p * (1 - kb / p)) }
if (PART %in% c("all", "singh")) {
  t0 <- Sys.time()
  res_sg <- mclapply(1:R, run_rep, Fm = F_sg, n = n_sg, models = sg_models, fitter = fit_sg, mc.cores = NC, mc.set.seed = FALSE)
  P_sg <- collect(res_sg); cxg <- do.call(rbind, lapply(res_sg, `[[`, "cx")); pag <- do.call(rbind, lapply(res_sg, `[[`, "par"))
  cat(sprintf("\nsingh2002 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  met_sg <- function(p, y) { b <- mean((p - y)^2)
    c(auc = auc(p, y), brier = b, sbrier = 1 - b / (mean(y) * (1 - mean(y))), slope = cal_slope_bin(p, y), slope6 = cal_slope_bin(p, y, 1e-6),
      extreme = mean(p < 1e-3 | p > 1 - 1e-3)) }
  rep_sg <- lapply(1:R, function(r) sapply(sg_models, function(m) met_sg(P_sg[, m, r], y_sg)))
  fold_diff <- function(P, Fm, y, m, ref, what) unlist(lapply(1:R, function(r) sapply(1:max(Fm[, r]), function(k) {
    i <- Fm[, r] == k
    if (what == "auc") auc(P[i, m, r], y[i]) - auc(P[i, ref, r], y[i]) else mean((P[i, m, r] - y[i])^2) - mean((P[i, ref, r] - y[i])^2) })))
  tab_sg <- do.call(rbind, lapply(sg_models, function(m) {
    ci <- if (m == "ridge") c(0, 0, 0) else nb_ci(fold_diff(P_sg, F_sg, y_sg, m, "ridge", "auc"), 1 / 4)
    cb <- if (m == "ridge") c(0, 0, 0) else nb_ci(fold_diff(P_sg, F_sg, y_sg, m, "ridge", "brier"), 1 / 4)
    data.frame(model = m, genes = if (m %in% colnames(cxg)) cx_txt(cxg, m) else "",
               auc = mean(pick(rep_sg, "auc")[m, ]), auc_sd = sd(pick(rep_sg, "auc")[m, ]),
               dauc = ci[1], dauc_lo = ci[2], dauc_hi = ci[3],
               brier = mean(pick(rep_sg, "brier")[m, ]), dbrier = cb[1], dbrier_lo = cb[2], dbrier_hi = cb[3],
               sbrier = mean(pick(rep_sg, "sbrier")[m, ]),
               slope = mean(pick(rep_sg, "slope")[m, ], na.rm = TRUE), slope_sd = sd(pick(rep_sg, "slope")[m, ], na.rm = TRUE),
               slope_e6 = mean(pick(rep_sg, "slope6")[m, ], na.rm = TRUE), extreme = mean(pick(rep_sg, "extreme")[m, ]),
               slope_med = median(pick(rep_sg, "slope")[m, ], na.rm = TRUE), slope_nrep = sum(!is.na(pick(rep_sg, "slope")[m, ])))
  }))
  write.csv(tab_sg, sprintf("code/data/V3_singh_metrics%s.csv", tag), row.names = FALSE)
  write.csv(data.frame(y = y_sg, P_sg[, , 1]), sprintf("code/data/V3_singh_pred%s.csv", tag), row.names = FALSE)
  cat(sprintf("singh2002：N = %d（癌 %d），p = %d；%d 次重复 × 5 折；genes 为用到的基因数（监督主成分为 m）\n", n_sg, sum(y_sg), ncol(x_sg), R))
  print(format(tab_sg, digits = 3), row.names = FALSE)
  cat("最近收缩质心的阈值：", f3g(quantile(pag[, "nsc_th"], c(0, 0.5, 1))), "\n")
  cat(sprintf("lambda 落在路径最小端的比例：岭 %.2f，lasso %.2f，弹性网 %.2f\n", mean(pag[, "ridge_edge"]), mean(pag[, "lasso_edge"]), mean(pag[, "enet_edge"])))
  stopifnot(all(pag[, c("lin_b", "rbf_b")] > 0))
  cat("线性 SVM 选到的 C："); print(table(pag[, "lin_cost"]))
  cat("Gaussian 核 SVM 选到的 (C, gamma × 中位距离平方)："); print(table(paste(pag[, "rbf_cost"], pag[, "rbf_gamma_md"])))
  cat("监督主成分选到的 m："); print(table(cxg[, "spc"]))
  # “好得不像真的”的检查：去掉基因身份，只用每个样本排序后的表达值，随机森林的 OOB AUC
  xs <- t(apply(x_sg, 1, sort)); colnames(xs) <- paste0("q", seq_len(ncol(xs))); set.seed(4000)
  rq <- ranger(x = xs, y = factor(y_sg, levels = 0:1), num.trees = 1000, probability = TRUE, num.threads = NC)
  set.seed(4001); rg <- ranger(x = x_sg, y = factor(y_sg, levels = 0:1), num.trees = 1000, probability = TRUE, num.threads = NC)
  cat(sprintf("随机森林 OOB AUC：全部基因 %.3f；只用每个样本排序后的表达值（无基因身份）%.3f\n",
              auc(rg$predictions[, "1"], y_sg), auc(rq$predictions[, "1"], y_sg)))
  qq <- apply(x_sg, 1, quantile, c(0.05, 0.95)); cat(sprintf("每个样本的 5%% 分位数：癌 %.3f，正常 %.3f（AUC %.3f）\n",
    mean(qq[1, y_sg == 1]), mean(qq[1, y_sg == 0]), auc(qq[1, ], y_sg)))
  # 稳定性
  S_all <- unlist(lapply(res_sg, `[[`, "sel"), recursive = FALSE)
  stab <- do.call(rbind, lapply(c("nsc", "lasso", "enet", "bh"), function(m) {
    S <- lapply(S_all, `[[`, m); k <- sapply(S, length)
    data.frame(model = m, k_med = median(k), k_min = min(k), k_max = max(k), stability = nogueira(S, ncol(x_sg)),
               top_freq = { tb <- sort(table(unlist(S)), decreasing = TRUE); if (length(tb)) as.numeric(tb[1]) / length(S) else NA })
  }))
  write.csv(stab, sprintf("code/data/V3_singh_stab%s.csv", tag), row.names = FALSE)
  cat(sprintf("基因集合的稳定性（%d 个训练折；Nogueira 指数，0 = 与随机选同样多个基因相当，1 = 每次都选同一组）：\n", length(S_all))); print(format(stab, digits = 3), row.names = FALSE)
  # 错误做法对照：标签置换后，先在全部样本上挑基因再交叉验证（7.10.2 节）。两种做法都用同一个岭 logistic、同一条 lambda 序列，
  # lambda 按内层 5 折的偏差选；“正确做法”在每个内层训练折里重新挑基因，“错误做法”始终用在全部 102 例上挑好的 50 个。
  LAM <- 10^seq(2, -3, length.out = 40)
  top50 <- function(X, y) order(-abs(tstat(X, y)))[1:50]
  ridge50 <- function(Xtr, ytr, Xte, fid, j_fixed = NULL) {
    sel <- function(X, y) if (is.null(j_fixed)) top50(X, y) else j_fixed
    dev <- rowSums(sapply(1:max(fid), function(k) { a <- fid != k; j <- sel(Xtr[a, ], ytr[a]); s <- std(Xtr[a, j], Xtr[!a, j, drop = FALSE])
      f <- glmnet(s$tr, ytr[a], family = "binomial", alpha = 0, standardize = FALSE, lambda = LAM)
      pp <- pmin(pmax(predict(f, s$te, type = "response"), 1e-12), 1 - 1e-12); yv <- ytr[!a]
      -2 * colSums(yv * log(pp) + (1 - yv) * log(1 - pp)) }))
    j <- sel(Xtr, ytr); s <- std(Xtr[, j], Xte[, j, drop = FALSE])
    f <- glmnet(s$tr, ytr, family = "binomial", alpha = 0, standardize = FALSE, lambda = LAM)
    as.numeric(predict(f, s$te, s = LAM[which.min(dev)], type = "response")) }
  res_leak <- mclapply(1:R, function(r) {
    set.seed(5000 + r); yp <- sample(y_sg); res <- c()
    for (lab in c("perm", "real")) {
      yy <- if (lab == "perm") yp else y_sg
      Fo <- if (lab == "perm") make_folds(n_sg, 5, yp) else F_sg[, r]       # 置换后按置换的标签重新分层
      j_all <- top50(x_sg, yy); pw <- pr_ <- numeric(n_sg)
      for (k in 1:5) { te <- Fo == k; tr <- !te; fid <- make_folds(sum(tr), 5, yy[tr])
        pw[te] <- ridge50(x_sg[tr, ], yy[tr], x_sg[te, , drop = FALSE], fid, j_fixed = j_all)
        pr_[te] <- ridge50(x_sg[tr, ], yy[tr], x_sg[te, , drop = FALSE], fid) }
      res <- c(res, setNames(c(auc(pw, yy), auc(pr_, yy)), paste(lab, c("wrong", "right"), sep = "_"))) }
    res }, mc.cores = NC, mc.set.seed = FALSE)
  stopifnot(!sapply(res_leak, inherits, "try-error"), !sapply(res_leak, is.null))
  leak <- do.call(rbind, res_leak); stopifnot(!anyNA(leak))
  write.csv(data.frame(rep = 1:R, leak), sprintf("code/data/V3_singh_leak%s.csv", tag), row.names = FALSE)
  cat("错误做法对照（前 50 个基因 + 岭 logistic，AUC 的平均，括号内为最小–最大）：\n")
  for (cn in colnames(leak)) cat(sprintf("  %s：%.3f（%.3f–%.3f）\n", cn, mean(leak[, cn]), min(leak[, cn]), max(leak[, cn])))
}

# =====================================================================
# 三、无监督：nci
# =====================================================================
if (PART %in% c("all", "nci")) {
  lab <- colnames(nci); X <- scale(t(nci), scale = FALSE)          # 64 × 6830，按基因中心化
  main <- names(which(table(lab) >= 5)); im <- which(lab %in% main)
  sv <- svd(X); Sc <- sv$u %*% diag(sv$d)                              # 主成分得分：欧氏距离与原数据相同
  ari <- function(a, b) { tb <- table(a, b); n <- sum(tb); s <- sum(choose(tb, 2)); s1 <- sum(choose(rowSums(tb), 2)); s2 <- sum(choose(colSums(tb), 2))
    e <- s1 * s2 / choose(n, 2); (s - e) / ((s1 + s2) / 2 - e) }
  cor_d <- function(M) as.dist(1 - cor(t(M)))
  methods <- list(
    km = function(M, S) kmeans(S, 8, nstart = 50, iter.max = 100)$cluster,
    km_pc10 = function(M, S) { S0 <- scale(S, scale = FALSE); v <- svd(S0, nu = 10, nv = 0)      # 主成分在传进来的样本上重新算
      kmeans(v$u %*% diag(v$d[1:10]), 8, nstart = 50, iter.max = 100)$cluster },
    ward = function(M, S) cutree(hclust(dist(S), "ward.D2"), 8),
    complete = function(M, S) cutree(hclust(dist(S), "complete"), 8),
    avg_cor = function(M, S) cutree(hclust(cor_d(M), "average"), 8))
  dists <- list(km = "e", km_pc10 = "e", ward = "e", complete = "e", avg_cor = "c")
  sil <- function(cl, M, S, kind) mean(silhouette(cl, if (kind == "e") dist(S) else cor_d(M))[, 3])
  stab_fun <- function(M, S, f, B = 100, full = f(M, S)) { mean(sapply(1:B, function(b) {
    i <- sort(sample(nrow(M), round(0.8 * nrow(M)))); ari(f(M[i, ], S[i, ]), full[i]) })) }
  r0 <- nrow(X) - 1                                                    # 中心化后秩为 n - 1
  null_data <- function() { Zs <- scale(matrix(rnorm(nrow(X) * r0), nrow(X)), scale = FALSE) / sqrt(nrow(X) - 1)   # 同样的主成分方差，单个正态峰
    S <- Zs %*% diag(sv$d[1:r0]); list(M = S %*% t(sv$v[, 1:r0]), S = S) }
  set.seed(3000); B <- if (PILOT) 10 else 100; NN <- if (PILOT) 3 else 20
  nulls <- lapply(1:NN, function(i) null_data())
  t0 <- Sys.time()
  res_nci <- mclapply(names(methods), function(nm) {
    set.seed(3100 + match(nm, names(methods))); f <- methods[[nm]]; cl <- unname(f(X, Sc))
    s_null <- sapply(nulls, function(z) { c0 <- f(z$M, z$S); c(sil = sil(c0, z$M, z$S, dists[[nm]])) })
    st_null <- mean(sapply(nulls[1:min(5, NN)], function(z) stab_fun(z$M, z$S, f, B = max(20, B / 5))))
    rep_same <- c(k562 = cl[lab == "K562A-repro"] == cl[lab == "K562B-repro"], mcf7 = cl[lab == "MCF7A-repro"] == cl[lab == "MCF7D-repro"])
    stopifnot(length(rep_same) == 2)
    list(cl = cl, row = data.frame(method = nm, ari = ari(cl[im], lab[im]), stab = stab_fun(X, Sc, f, B, full = cl), sil = sil(cl, X, Sc, dists[[nm]]),
               stab_null = st_null, sil_null = mean(s_null), sil_null_max = max(s_null),
               k562_same = rep_same[["k562"]], mcf7_same = rep_same[["mcf7"]],
               sizes = paste(sort(table(cl), decreasing = TRUE), collapse = "/")))
  }, mc.cores = NC, mc.set.seed = FALSE)
  stopifnot(!sapply(res_nci, inherits, "try-error"), !sapply(res_nci, is.null))
  tab_nci <- do.call(rbind, lapply(res_nci, `[[`, "row")); stopifnot(nrow(tab_nci) == length(methods), !anyNA(tab_nci[, 2:7]))
  cat(sprintf("\nnci 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  write.csv(tab_nci, sprintf("code/data/V3_nci_metrics%s.csv", tag), row.names = FALSE)
  cat(sprintf("nci：%d 株 × %d 个基因；主要类别 %d 类共 %d 株；K = 8；子抽样 %d 次；零数据 %d 份（稳定性用前 5 份、每份 %d 次子抽样）\n",
              nrow(X), ncol(X), length(main), length(im), B, NN, max(20, B / 5)))
  print(format(tab_nci, digits = 3), row.names = FALSE)
  pc <- 100 * sv$d^2 / sum(sv$d^2); cat(sprintf("前 2 / 10 个主成分解释的方差：%.1f%% / %.1f%%\n", sum(pc[1:2]), sum(pc[1:10])))
  for (nm in c("km", "avg_cor")) { tb <- table(lab, res_nci[[match(nm, names(methods))]]$cl); cat(sprintf("%s 各类分布：\n", nm)); print(tb) }
}
