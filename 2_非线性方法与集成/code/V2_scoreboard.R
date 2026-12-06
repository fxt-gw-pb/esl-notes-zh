# V2 记分牌（第二版）：卷二学过的非线性方法与集成方法，在卷一记分牌的同两份数据（SAheart 二分类、prostate 连续结局）上的样本外表现。
# 运行：在卷二目录下 taskpolicy -b Rscript code/V2_scoreboard.R > code/V2_scoreboard.out
#   （3 核并行，约 7 分钟；环境变量 V2_PILOT=1 时只跑 2 次重复，用来试跑。）
#
# 方案与第一版相同（见卷一 code/V1_scoreboard.R 开头）：
#   - 20 次重复的 10 折交叉验证；同一次重复里各模型用同一套分折（配对比较）；SAheart 按 chd 分层。
#   - 需要调参的方法只在外层训练折内部调（嵌套），内层 10 折各方法共用同一套分折：
#       分类 / 回归树：按内层交叉验证误差最小剪枝（rpart 的 xval 直接用这套分折）；
#       boosting：按内层交叉验证的偏差（SAheart）或平方误差（prostate）最小选树的棵数。
#     GAM 的光滑参数用 REML 选，MARS 用 GCV 剪枝，随机森林用默认参数，这三种不再套内层交叉验证。
#   - 指标：每次重复把 10 折的样本外预测拼起来算一次，再对 20 次重复取平均（另给重复间标准差）。
#   - 与参照模型（SAheart：全变量 logistic 回归；prostate：最小二乘）的差：各折分别算差，
#     用 Nadeau 与 Bengio（2003）修正的重复交叉验证 t 区间（近似，不是精确的置信区间）。
#   - 变量与卷一相同：SAheart 用表 4.2 的 7 个变量，prostate 用 8 个变量。
#   - 固定的设定：自然样条 logistic 是各连续变量 df = 4 的全模型（不做 5.2.2 节的向后删除）；MARS degree = 2（SAheart 上 earth 先按 0/1 的
#     平方误差与 GCV 选基函数，再对选中的基函数拟合 logistic）；boosting 每棵树分裂 2 次、学习率 0.01、抽一半样本，最小结点 10（SAheart）/ 5（prostate）；
#     prostate 的回归树 minsplit = 10。分类树按内层交叉验证的误分类率剪枝（rpart 的默认，也是 9.2 节的常见做法）；另跑一个按 Brier 剪枝的
#     概率树（rpart 对 0/1 做回归树）作敏感性分析，只打印，不进表。
#   - 校准斜率：预测概率截断到 [0.001, 0.999] 再取 logit（随机森林 500 棵树的投票分辨率是 0.002）；另打印截断到 1e-6 时的结果作对照。
#   - 复杂度不含截距（与卷一一致）：GAM 为有效自由度之和减 1，MARS 为保留的基函数个数减 1。
suppressMessages({library(mgcv); library(splines); library(rpart); library(randomForest); library(gbm); library(earth); library(parallel)})
load("../common/data/ElemStatLearn/SAheart.RData")
load("../common/data/ElemStatLearn/prostate.RData")
dir.create("code/data", showWarnings = FALSE)
RNGkind("L'Ecuyer-CMRG"); set.seed(2026)
PILOT <- Sys.getenv("V2_PILOT") == "1"
R <- if (PILOT) 2 else 20; K <- 10; NC <- 3
GBM_MAX <- 2000

make_folds <- function(n, K, strata = NULL) {
  if (is.null(strata)) return(sample(rep_len(1:K, n)))
  f <- integer(n)
  for (s in unique(strata)) { i <- which(strata == s); f[i] <- sample(rep_len(1:K, length(i))) }
  f
}
auc <- function(p, y) { r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
cal_slope_bin <- function(p, y, eps = 1e-3) {
  if (sd(p) < 1e-8) return(NA_real_)                   # 退化为常数预测时斜率无定义
  p <- pmin(pmax(p, eps), 1 - eps); unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) }
nb_ci <- function(d, ratio) { J <- length(d); se <- sqrt((1 / J + ratio) * var(d)); mean(d) + c(0, -1, 1) * qt(0.975, J - 1) * se }
pick <- function(L, what) sapply(L, function(M) M[what, ])

# boosting：用给定的内层分折选棵数（最小交叉验证损失），再在整个训练集上拟合
gbm_cv <- function(form, d_tr, d_te, fid, dist, minobs) {
  ntr <- seq_len(GBM_MAX); yname <- all.vars(form)[1]
  loss <- function(y, f) if (dist == "bernoulli") -2 * colMeans(y * f - log1p(exp(f))) else colMeans((y - f)^2)
  L <- sapply(1:max(fid), function(k) {
    a <- fid != k
    g <- gbm(form, distribution = dist, data = d_tr[a, ], n.trees = GBM_MAX, interaction.depth = 2,
             shrinkage = 0.01, n.minobsinnode = minobs, bag.fraction = 0.5, verbose = FALSE)
    f <- predict(g, d_tr[!a, ], n.trees = ntr)            # 连接函数尺度，列 = 棵数
    loss(d_tr[[yname]][!a], f) * sum(!a)
  })
  best <- unname(which.min(rowSums(L)))
  g <- gbm(form, distribution = dist, data = d_tr, n.trees = best, interaction.depth = 2,
           shrinkage = 0.01, n.minobsinnode = minobs, bag.fraction = 0.5, verbose = FALSE)
  list(pred = predict(g, d_te, n.trees = best, type = "response"), ntree = best)
}
prune_min <- function(t) {                             # 剪到内层交叉验证误差最小的子树；cp 取该子树最优区间的中点，避开浮点边界
  cp <- t$cptable; i <- which.min(cp[, "xerror"])
  cut <- if (i == 1L) cp[1, "CP"] + 1 else (cp[i, "CP"] + cp[i - 1L, "CP"]) / 2
  pt <- prune(t, cp = cut); stopifnot(sum(pt$frame$var == "<leaf>") == cp[i, "nsplit"] + 1); pt }

# =====================================================================
# 1. SAheart：logistic（参照）、自然样条 logistic（各连续变量 df = 4 的全模型）、GAM、分类树、MARS、随机森林、boosting
# =====================================================================
sa <- SAheart[, c("sbp", "tobacco", "ldl", "famhist", "obesity", "alcohol", "age", "chd")]
y_sa <- sa$chd; n_sa <- nrow(sa)
sa_models <- c("logit", "nspline", "gam", "tree", "mars", "rf", "boost", "tree_b")   # tree_b：按 Brier 剪枝的敏感性分析
fit_sa <- function(tr, te) {
  d_tr <- sa[tr, ]; d_te <- sa[te, ]; fid <- make_folds(length(tr), 10, y_sa[tr])
  out <- list(); cx <- list()
  out$logit <- predict(glm(chd ~ ., binomial, d_tr), d_te, type = "response")
  out$nspline <- predict(glm(chd ~ ns(sbp, 4) + ns(tobacco, 4) + ns(ldl, 4) + famhist + ns(obesity, 4) + ns(alcohol, 4) + ns(age, 4),
                             binomial, d_tr), d_te, type = "response")
  gm <- gam(chd ~ s(sbp) + s(tobacco) + s(ldl) + famhist + s(obesity) + s(alcohol) + s(age), family = binomial, data = d_tr, method = "REML")
  out$gam <- as.numeric(predict(gm, d_te, type = "response")); cx$gam <- sum(gm$edf) - 1
  t <- prune_min(rpart(factor(chd) ~ ., d_tr, method = "class", control = rpart.control(cp = 0, xval = fid)))
  out$tree <- predict(t, d_te, type = "prob")[, "1"]; cx$tree <- sum(t$frame$var == "<leaf>")
  tb <- prune_min(rpart(chd ~ ., d_tr, method = "anova", control = rpart.control(cp = 0, xval = fid)))
  out$tree_b <- predict(tb, d_te); cx$tree_b <- sum(tb$frame$var == "<leaf>")
  ms <- earth(chd ~ ., d_tr, degree = 2, glm = list(family = binomial))
  out$mars <- as.numeric(predict(ms, d_te, type = "response")); cx$mars <- length(ms$selected.terms) - 1
  out$rf <- predict(randomForest(factor(chd) ~ ., d_tr, ntree = 500), d_te, type = "prob")[, "1"]
  b <- gbm_cv(chd ~ ., d_tr, d_te, fid, "bernoulli", 10)
  out$boost <- b$pred; cx$boost <- b$ntree
  list(pred = out, cx = cx)
}
F_sa <- sapply(1:R, function(r) make_folds(n_sa, K, y_sa))
run_rep <- function(r, Fm, n, models, fitter) {
  set.seed(1000 + r)
  P <- matrix(NA, n, length(models), dimnames = list(NULL, models)); cxl <- list()
  for (k in 1:K) {
    te <- which(Fm[, r] == k); res <- fitter(which(Fm[, r] != k), te)
    for (m in models) P[te, m] <- res$pred[[m]]
    cxl[[k]] <- unlist(res$cx)
  }
  list(P = P, cx = do.call(rbind, cxl))
}
t0 <- Sys.time()
res_sa <- mclapply(1:R, run_rep, Fm = F_sa, n = n_sa, models = sa_models, fitter = fit_sa, mc.cores = NC, mc.set.seed = FALSE)
stopifnot(!sapply(res_sa, inherits, "try-error"), !sapply(res_sa, is.null))
P_sa <- simplify2array(lapply(res_sa, `[[`, "P")); stopifnot(!anyNA(P_sa)); cxs <- do.call(rbind, lapply(res_sa, `[[`, "cx"))
cat(sprintf("SAheart 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

met_sa <- function(p, y) { b <- mean((p - y)^2)
  c(auc = auc(p, y), brier = b, sbrier = 1 - b / (mean(y) * (1 - mean(y))), slope = cal_slope_bin(p, y), slope6 = cal_slope_bin(p, y, 1e-6)) }
rep_sa <- lapply(1:R, function(r) sapply(sa_models, function(m) met_sa(P_sa[, m, r], y_sa)))
fold_diff_sa <- function(m, what, ref = "logit") unlist(lapply(1:R, function(r) sapply(1:K, function(k) {
  i <- F_sa[, r] == k
  if (what == "auc") auc(P_sa[i, m, r], y_sa[i]) - auc(P_sa[i, ref, r], y_sa[i])
  else mean((P_sa[i, m, r] - y_sa[i])^2) - mean((P_sa[i, ref, r] - y_sa[i])^2) })))
ratio_sa <- (n_sa / K) / (n_sa - n_sa / K)
f3g <- function(v) trimws(formatC(v, digits = 3, format = "fg"))
cx_txt <- function(M, col) if (col %in% colnames(M)) sprintf("%s（%s--%s）", f3g(median(M[, col])), f3g(min(M[, col])), f3g(max(M[, col]))) else ""
tab_sa <- do.call(rbind, lapply(sa_models, function(m) {
  ci <- if (m == "logit") c(0, 0, 0) else nb_ci(fold_diff_sa(m, "auc"), ratio_sa)
  cb <- if (m == "logit") c(0, 0, 0) else nb_ci(fold_diff_sa(m, "brier"), ratio_sa)
  data.frame(model = m, cx = cx_txt(cxs, m),
             auc = mean(pick(rep_sa, "auc")[m, ]), auc_sd = sd(pick(rep_sa, "auc")[m, ]),
             dauc = ci[1], dauc_lo = ci[2], dauc_hi = ci[3],
             brier = mean(pick(rep_sa, "brier")[m, ]), dbrier = cb[1], dbrier_lo = cb[2], dbrier_hi = cb[3],
             sbrier = mean(pick(rep_sa, "sbrier")[m, ]),
             slope = mean(pick(rep_sa, "slope")[m, ], na.rm = TRUE), slope_sd = sd(pick(rep_sa, "slope")[m, ], na.rm = TRUE),
             slope_e6 = mean(pick(rep_sa, "slope6")[m, ], na.rm = TRUE), slope_nrep = sum(!is.na(pick(rep_sa, "slope")[m, ])))
}))
tag <- if (PILOT) "_pilot" else ""
write.csv(tab_sa, sprintf("code/data/V2_saheart_metrics%s.csv", tag), row.names = FALSE)
write.csv(data.frame(chd = y_sa, P_sa[, , 1]), sprintf("code/data/V2_saheart_pred%s.csv", tag), row.names = FALSE)
cat(sprintf("SAheart：N = %d，chd = 1 有 %d 人（%.1f%%）；%d 次重复 × %d 折；复杂度：GAM 为有效自由度之和，树为叶子数，MARS 为保留的基函数数，boosting 为棵数\n",
            n_sa, sum(y_sa), 100 * mean(y_sa), R, K))
print(format(tab_sa, digits = 3), row.names = FALSE)
cat(sprintf("boosting 选到上限 %d 棵的比例：%.2f；树只剩根结点的比例：%.2f；按 Brier 剪枝的树只剩根结点的比例：%.2f；MARS 只剩截距的比例：%.2f\n",
            GBM_MAX, mean(cxs[, "boost"] == GBM_MAX), mean(cxs[, "tree"] == 1), mean(cxs[, "tree_b"] == 1), mean(cxs[, "mars"] == 0)))
cat(sprintf("敏感性：按 Brier 剪枝的分类树 AUC %.3f、校准斜率 %.2f、叶子数中位数 %s（按误分类率剪枝的为 AUC %.3f、斜率 %.2f）\n",
            tab_sa$auc[tab_sa$model == "tree_b"], tab_sa$slope[tab_sa$model == "tree_b"], f3g(median(cxs[, "tree_b"])),
            tab_sa$auc[tab_sa$model == "tree"], tab_sa$slope[tab_sa$model == "tree"]))

# =====================================================================
# 2. prostate：最小二乘（参照）、GAM、回归树、MARS、随机森林、boosting
# =====================================================================
pr <- prostate[, 1:9]
y_pr <- pr$lpsa; n_pr <- nrow(pr)
pr_models <- c("ls", "gam", "tree", "mars", "rf", "boost")
fit_pr <- function(tr, te) {
  d_tr <- pr[tr, ]; d_te <- pr[te, ]; fid <- make_folds(length(tr), 10)
  out <- list(); cx <- list()
  out$ls <- predict(lm(lpsa ~ ., d_tr), d_te)
  gm <- gam(lpsa ~ s(lcavol, k = 5) + s(lweight, k = 5) + s(age, k = 5) + s(lbph, k = 5) + svi + s(lcp, k = 5) + gleason + s(pgg45, k = 5),
            data = d_tr, method = "REML")
  out$gam <- as.numeric(predict(gm, d_te)); cx$gam <- sum(gm$edf) - 1
  t <- prune_min(rpart(lpsa ~ ., d_tr, method = "anova", control = rpart.control(cp = 0, minsplit = 10, xval = fid)))
  out$tree <- predict(t, d_te); cx$tree <- sum(t$frame$var == "<leaf>")
  ms <- earth(lpsa ~ ., d_tr, degree = 2)
  out$mars <- as.numeric(predict(ms, d_te)); cx$mars <- length(ms$selected.terms) - 1
  out$rf <- predict(randomForest(lpsa ~ ., d_tr, ntree = 500), d_te)
  b <- gbm_cv(lpsa ~ ., d_tr, d_te, fid, "gaussian", 5)
  out$boost <- b$pred; cx$boost <- b$ntree
  list(pred = out, cx = cx)
}
F_pr <- sapply(1:R, function(r) make_folds(n_pr, K))
t0 <- Sys.time()
res_pr <- mclapply(1:R, run_rep, Fm = F_pr, n = n_pr, models = pr_models, fitter = fit_pr, mc.cores = NC, mc.set.seed = FALSE)
stopifnot(!sapply(res_pr, inherits, "try-error"), !sapply(res_pr, is.null))
P_pr <- simplify2array(lapply(res_pr, `[[`, "P")); stopifnot(!anyNA(P_pr)); cxp <- do.call(rbind, lapply(res_pr, `[[`, "cx"))
cat(sprintf("\nprostate 用时 %.1f 分钟\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
met_pr <- function(p, y) c(mse = mean((y - p)^2), r2 = 1 - mean((y - p)^2) / mean((y - mean(y))^2),
                           slope = if (sd(p) < 1e-8) NA_real_ else unname(coef(lm(y ~ p))[2]))
rep_pr <- lapply(1:R, function(r) sapply(pr_models, function(m) met_pr(P_pr[, m, r], y_pr)))
fold_mse_diff <- function(m, ref = "ls") unlist(lapply(1:R, function(r) sapply(1:K, function(k) {
  i <- F_pr[, r] == k; mean((y_pr[i] - P_pr[i, m, r])^2) - mean((y_pr[i] - P_pr[i, ref, r])^2) })))
ratio_pr <- (n_pr / K) / (n_pr - n_pr / K)
tab_pr <- do.call(rbind, lapply(pr_models, function(m) {
  ci <- if (m == "ls") c(0, 0, 0) else nb_ci(fold_mse_diff(m), ratio_pr)
  data.frame(model = m, cx = if (m == "ls") "8" else cx_txt(cxp, m),
             mse = mean(pick(rep_pr, "mse")[m, ]), mse_sd = sd(pick(rep_pr, "mse")[m, ]),
             dmse = ci[1], dmse_lo = ci[2], dmse_hi = ci[3],
             r2 = mean(pick(rep_pr, "r2")[m, ]), slope = mean(pick(rep_pr, "slope")[m, ], na.rm = TRUE), slope_sd = sd(pick(rep_pr, "slope")[m, ], na.rm = TRUE),
             slope_nrep = sum(!is.na(pick(rep_pr, "slope")[m, ])))
}))
write.csv(tab_pr, sprintf("code/data/V2_prostate_metrics%s.csv", tag), row.names = FALSE)
cat(sprintf("prostate：N = %d，lpsa 方差 %.3f；%d 次重复 × %d 折\n", n_pr, mean((y_pr - mean(y_pr))^2), R, K))
print(format(tab_pr, digits = 3), row.names = FALSE)
cat(sprintf("boosting 选到上限 %d 棵的比例：%.2f；树只剩根结点的比例：%.2f；MARS 只剩截距的比例：%.2f\n",
            GBM_MAX, mean(cxp[, "boost"] == GBM_MAX), mean(cxp[, "tree"] == 1), mean(cxp[, "mars"] == 0)))
# 自检：最小二乘的结果应与卷一记分牌一致（分折不同，只比大致水平：卷一 MSE 0.549）
