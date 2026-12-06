# C09 补充图数据：随机森林预测值的刀切法与无穷小刀切法标准误（CASI 式 (17.3)–(17.6)、(17.19)–(17.21)）
# 1. 模拟：ESL 式 (15.8) 的设定（N = 100，p = 50，y = sum(X)/sqrt(p) + e），m = 5。
#    固定 20 个测试点；在 R 个训练集上各长一片 2000 棵树的森林（keep.inbag），
#    “真”方差 = 各训练集森林预测在该点的方差；每个训练集上用前 B 棵树算四种方差估计，看偏倚怎样随 B 变（C09_se_B.csv），
#    以及单个训练集上估计的标准误离真值有多远（C09_se_spread.csv）。
# 2. 南非心脏病数据：分类森林，2/3 训练、1/3 测试，画预测概率与标准误（对照 CASI 图 17.4）。
# 运行：taskpolicy -b Rscript code/C09_rf_se.R > code/C09_rf_se.out（单核约 5 分钟）
suppressMessages(library(randomForest))
dir.create("code/data", showWarnings = FALSE)

# P: B x K 矩阵（每棵树在 K 个点上的预测）；Nb: n x B 矩阵（自助样本中各观测的出现次数）
var_est <- function(P, Nb) {
  B <- nrow(P); n <- nrow(Nb)
  rf <- colMeans(P)
  Pc <- sweep(P, 2, rf)                                   # r_b(x0) - r_rf(x0)
  v <- colMeans(Pc^2)                                     # 式 (17.6)
  Z <- (Nb == 0) * 1                                      # 观测 i 不在第 b 个自助样本中
  rf_i <- (Z %*% P) / rowSums(Z)                          # 式 (17.1) 用在 x0 上：n x K
  VJ <- (n - 1) / n * colSums(sweep(rf_i, 2, rf)^2)       # 式 (17.4)
  C <- ((Nb - 1) %*% Pc) / B                              # 式 (17.20)：n x K
  VIJ <- colSums(C^2)                                     # 式 (17.19)
  cbind(J = VJ, J_U = VJ - (exp(1) - 1) * n / B * v,      # 式 (17.5)
        IJ = VIJ, IJ_U = VIJ - n / B * v,                 # 式 (17.21)
        v = v, rf = rf)
}

# ---------- 1. 模拟 ----------
p <- 50; N <- 100; m <- 5; Bmax <- 2000; R <- 300; K <- 20
Bgrid <- c(25, 50, 100, 200, 500, 1000, 2000)
gen <- function(n) { X <- matrix(rnorm(n * p), n, p); list(X = X, y = rowSums(X) / sqrt(p) + rnorm(n)) }
set.seed(17001)
Xte <- matrix(rnorm(K * p), K, p); mu <- rowSums(Xte) / sqrt(p)
est <- array(NA, c(R, length(Bgrid), K, 4), dimnames = list(NULL, Bgrid, NULL, c("J", "J_U", "IJ", "IJ_U")))
pred <- matrix(NA, R, K); vwithin <- matrix(NA, R, K)
t0 <- Sys.time()
for (r in 1:R) {
  set.seed(17100 + r)
  d <- gen(N)
  f <- randomForest(d$X, d$y, ntree = Bmax, mtry = m, keep.inbag = TRUE)
  P <- t(predict(f, Xte, predict.all = TRUE)$individual)  # Bmax x K
  for (j in seq_along(Bgrid)) {
    b <- seq_len(Bgrid[j]); e <- var_est(P[b, , drop = FALSE], f$inbag[, b, drop = FALSE])
    est[r, j, , ] <- e[, 1:4]
    if (Bgrid[j] == Bmax) { pred[r, ] <- e[, "rf"]; vwithin[r, ] <- e[, "v"] }
  }
}
cat("模拟用时", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "分钟\n")
vtrue <- apply(pred, 2, var)                              # 训练集之间的方差（B = 2000 的森林，含很小的蒙特卡罗方差）
cat("\n1. 模拟（N = 100, p = 50, m = 5, R =", R, "个训练集, K =", K, "个测试点）\n")
cat("  真方差（训练集之间）中位数", signif(median(vtrue), 3), "，范围", signif(min(vtrue), 3), "–", signif(max(vtrue), 3), "\n")
cat("  单棵树方差 v(x0) 中位数", signif(median(vwithin), 3), "；B = 2000 时森林自身的蒙特卡罗方差约 v/B =", signif(median(vwithin) / Bmax, 2), "\n")
cat("  森林预测的偏倚（平均预测 - 真值）：绝对值中位数", signif(median(abs(colMeans(pred) - mu)), 3), "\n")

# 1a 各 B 下：估计方差 / 真方差（先对训练集平均，再对测试点取中位数）；负值比例
rows <- list()
for (j in seq_along(Bgrid)) for (k in dimnames(est)[[4]]) {
  ratio <- colMeans(est[, j, , k]) / vtrue
  rows[[length(rows) + 1]] <- data.frame(B = Bgrid[j], est = k, ratio_med = median(ratio),
    ratio_lo = min(ratio), ratio_hi = max(ratio), neg = mean(est[, j, , k] < 0))
}
byB <- do.call(rbind, rows)
write.csv(byB, "code/data/C09_se_B.csv", row.names = FALSE)
cat("\n  估计方差 / 真方差（20 个测试点的中位数 [最小, 最大]），负值比例\n")
print(format(transform(byB, ratio_med = round(ratio_med, 2), ratio_lo = round(ratio_lo, 2), ratio_hi = round(ratio_hi, 2), neg = round(neg, 3))), row.names = FALSE)

# 1b B = 2000：每个测试点的真标准误与估计的标准误（负值截为 0）
jB <- which(Bgrid == Bmax)
pts <- data.frame(k = 1:K, mu = mu, sd_true = sqrt(vtrue))
for (k in c("J_U", "IJ_U")) {
  s <- sqrt(pmax(est[, jB, , k], 0))
  pts[[paste0(k, "_mean")]] <- colMeans(s)
  pts[[paste0(k, "_q10")]] <- apply(s, 2, quantile, 0.1)
  pts[[paste0(k, "_q90")]] <- apply(s, 2, quantile, 0.9)
}
cat("\n  B = 2000 时各测试点：真标准误与估计标准误的平均（10%–90% 分位）\n")
print(format(pts, digits = 3), row.names = FALSE)
cat("  估计/真（标准误，20 点中位数）：J_U", round(median(pts$J_U_mean / pts$sd_true), 2),
    "，IJ_U", round(median(pts$IJ_U_mean / pts$sd_true), 2), "\n")

# 1c' 名义 95% 区间 pred ± 1.96 se 的覆盖率：覆盖森林预测的期望 E[r_rf(x0)]（标准误估计的对象），还是覆盖真值 mu(x0)
Er <- colMeans(pred)
cover <- function(se, target) mean(abs(pred - rep(target, each = R)) <= 1.96 * se)
cat("\n  名义 95% 区间（B = 2000）的覆盖率：           覆盖 E[r_rf(x0)]   覆盖真值 mu(x0)\n")
for (k in c("J_U", "IJ_U")) {
  se <- sqrt(pmax(est[, jB, , k], 0))
  cat(sprintf("    %-5s                                  %.3f            %.3f\n", k, cover(se, Er), cover(se, mu)))
}
se0 <- matrix(sqrt(vtrue), R, K, byrow = TRUE)
cat(sprintf("    用真标准误                             %.3f            %.3f\n", cover(se0, Er), cover(se0, mu)))
cat("  各点偏倚 E[r_rf] - mu 与真标准误之比：绝对值中位数", round(median(abs(Er - mu) / sqrt(vtrue)), 2),
    "，范围", paste(round(range((Er - mu) / sqrt(vtrue)), 2), collapse = " 到 "), "\n")
cat("  mu 与偏倚的相关（森林把预测往 0 拉）：", round(cor(mu, Er - mu), 3), "；偏倚对 mu 的回归斜率", round(coef(lm(I(Er - mu) ~ mu))[2], 2), "\n")

# 1c 单个训练集上的标准误 / 真标准误（负的方差估计截为 0）：分位数与截为 0 的比例，R x K 个值合在一起
qs <- c(0.05, 0.25, 0.5, 0.75, 0.95); rows <- list()
for (Bv in c(200, 500, 1000, 2000)) for (k in c("J_U", "IJ_U")) {
  s <- sqrt(pmax(est[, as.character(Bv), , k], 0)) / rep(sqrt(vtrue), each = R)
  q <- quantile(s, qs, na.rm = TRUE)
  rows[[length(rows) + 1]] <- data.frame(B = Bv, est = k, q05 = q[1], q25 = q[2], q50 = q[3], q75 = q[4], q95 = q[5],
                                         zero = mean(s == 0, na.rm = TRUE), within20 = mean(abs(s - 1) <= 0.2, na.rm = TRUE))
}
spread <- do.call(rbind, rows)
write.csv(spread, "code/data/C09_se_spread.csv", row.names = FALSE)
cat("\n  单个训练集的标准误 / 真标准误（300 x 20 个值的分位数；zero = 截为 0 的比例；within20 = 落在真值 ±20% 内的比例）\n")
print(format(spread, digits = 2), row.names = FALSE)

# ---------- 2. 南非心脏病数据 ----------
load("../common/data/ElemStatLearn/SAheart.RData")
d <- SAheart; d$chd <- factor(d$chd)
set.seed(17200)
tr <- sample(nrow(d), round(2 / 3 * nrow(d)))
f <- randomForest(chd ~ ., data = d[tr, ], ntree = 4000, keep.inbag = TRUE)
P <- t((predict(f, d[-tr, ], predict.all = TRUE)$individual == "1") * 1)   # 4000 x 测试例数
e <- var_est(P, f$inbag)
sa <- data.frame(prob = e[, "rf"], se_IJ_U = sqrt(pmax(e[, "IJ_U"], 0)), se_J_U = sqrt(pmax(e[, "J_U"], 0)),
                 se_J = sqrt(e[, "J"]), chd = as.integer(as.character(d$chd[-tr])))
sa$miss <- as.integer((sa$prob > 0.5) != (sa$chd == 1))
write.csv(sa, "code/data/C09_saheart.csv", row.names = FALSE)
cat("\n2. 南非心脏病数据（训练", length(tr), "例，测试", nrow(sa), "例，4000 棵树，mtry =", f$mtry, "）\n")
cat("  测试误分类率", round(mean(sa$miss), 3), "；IJ_U 为负被截为 0 的", sum(e[, "IJ_U"] < 0), "例，J_U", sum(e[, "J_U"] < 0), "例\n")
cat("  标准误（IJ_U）中位数", round(median(sa$se_IJ_U), 3), "，范围", round(min(sa$se_IJ_U), 3), "–", round(max(sa$se_IJ_U), 3), "\n")
cat("  按预测概率分组的 IJ_U 标准误中位数：\n")
g <- cut(sa$prob, c(-0.01, 0.1, 0.3, 0.5, 0.7, 1.01))
print(round(tapply(sa$se_IJ_U, g, median), 3)); print(table(g))
cat("  每例 J_U 与 IJ_U 标准误之比的中位数", round(median(sa$se_J_U / pmax(sa$se_IJ_U, 1e-9)), 2), "\n")
cat("  预测概率 0.25–0.45 的病人：", sum(sa$prob > 0.25 & sa$prob < 0.45), "例，IJ_U 标准误范围",
    paste(round(range(sa$se_IJ_U[sa$prob > 0.25 & sa$prob < 0.45]), 3), collapse = "–"), "\n")
