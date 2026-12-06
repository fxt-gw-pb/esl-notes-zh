# S07：复现 ESL 7.10.2、7.10.3、7.11 的三个模拟（预测变量与类别都独立，真实错误率 0.5）
#   (1) 7.10.2：N = 50、p = 5000，按相关挑 100 个变量 + 1 近邻，5 折 CV 的错误做法与正确做法（50 次）；
#       以及图 7.10 上图：随机 10 个样本上，预选 100 个变量与类别的相关的平均值（原书约 0.28）。
#   (2) 7.10.3：N = 20、p = 500，树桩（单次切分）的 5 折 CV（50 次，原书平均约 50%）。
#   (3) 7.11：1 近邻 + 无信息数据，Err_boot、Err^(1)、.632、.632+（原书 0.184、0.5、0.316、0.5）。
# 运行：Rscript code/S07_cv_sims.R（约 10 秒）；结果另存 code/data/S07_cvsims.csv 供补充图用。
suppressMessages(library(class))
set.seed(20261204)

## (1) 错误与正确的交叉验证 -------------------------------------------------
N <- 50; P <- 5000; NSEL <- 100; K <- 5
# 原书“与类别相关最高的 100 个”：按带符号的相关排序（按绝对值排时，图 7.10 上图的平均相关会接近 0，与原书的 0.28 不符）
screen <- function(X, y, m) order(-cor(X, y))[1:m]
screen_abs <- function(X, y, m) order(-abs(cor(X, y)))[1:m]   # 对照：按绝对值排序
cv_wrong_right <- function() {
  X <- matrix(rnorm(N * P), N, P); y <- rep(0:1, each = N / 2)
  fold <- sample(rep(1:K, length.out = N))
  sel_all <- screen(X, y, NSEL)                           # 错误做法：用全部样本筛选
  sel_abs <- screen_abs(X, y, NSEL)
  e_wrong <- e_right <- e_abs <- 0
  for (k in 1:K) {
    te <- fold == k
    p1 <- knn1(X[!te, sel_all], X[te, sel_all], factor(y[!te]))
    e_wrong <- e_wrong + sum(p1 != y[te])
    p3 <- knn1(X[!te, sel_abs], X[te, sel_abs], factor(y[!te]))
    e_abs <- e_abs + sum(p3 != y[te])
    sel_k <- screen(X[!te, ], y[!te], NSEL)               # 正确做法：每折内重新筛选
    p2 <- knn1(X[!te, sel_k], X[te, sel_k], factor(y[!te]))
    e_right <- e_right + sum(p2 != y[te])
  }
  # 图 7.10：随机 10 个样本上的相关（上图：全样本预选；下图：只用其余 40 个样本选）
  s10 <- sample(N, 10)
  r_wrong <- mean(cor(X[s10, sel_all], y[s10]))
  r_right <- mean(cor(X[s10, screen(X[-s10, ], y[-s10], NSEL)], y[s10]))
  c(wrong = e_wrong / N, right = e_right / N, r_wrong = r_wrong, r_right = r_right, wrong_abs = e_abs / N)
}
res1 <- t(replicate(50, cv_wrong_right()))
cat("(1) 7.10.2 节，50 次模拟的平均：\n")
cat(sprintf("    CV 错误率：错误做法 %.3f（原书 3%%），正确做法 %.3f（真实 0.5）\n",
            mean(res1[, "wrong"]), mean(res1[, "right"])))
cat(sprintf("    10 个样本上预选变量与类别的平均相关：错误做法 %.2f（原书约 0.28），正确做法 %.2f（原书约 0）\n",
            mean(res1[, "r_wrong"]), mean(res1[, "r_right"])))
cat(sprintf("    对照：错误做法改按相关的绝对值挑 100 个，CV 错误率 %.3f\n", mean(res1[, "wrong_abs"])))

## (2) 树桩的交叉验证 --------------------------------------------------------
N2 <- 20; P2 <- 500
stump_fit <- function(X, y) {          # 对每个变量、每个切分点、两个方向，取训练错误最少者
  n <- length(y); best <- list(err = Inf); m <- 1:(n - 1)
  for (j in seq_len(ncol(X))) {
    o <- order(X[, j]); cs <- cumsum(y[o])[m]
    e0 <- cs + (n - m) - (sum(y) - cs)   # 左边判 0、右边判 1 时的错误数
    e <- pmin(e0, n - e0); i <- which.min(e)
    if (e[i] < best$err) {
      xs <- X[o, j]
      best <- list(err = e[i], j = j, s = (xs[i] + xs[i + 1]) / 2, dir = as.integer(e0[i] > n - e0[i]))
    }
  }
  best
}
stump_pred <- function(b, X) ifelse(X[, b$j] <= b$s, b$dir, 1 - b$dir)
cv_stump <- function() {
  X <- matrix(rnorm(N2 * P2), N2, P2); y <- rep(0:1, each = N2 / 2)
  fold <- sample(rep(1:5, length.out = N2)); e <- 0
  full <- stump_fit(X, y)
  for (k in 1:5) {
    te <- fold == k; b <- stump_fit(X[!te, ], y[!te])
    e <- e + sum(stump_pred(b, X[te, , drop = FALSE]) != y[te])
  }
  c(train = full$err / N2, cv = e / N2)
}
res2 <- t(replicate(50, cv_stump()))
cat("\n(2) 7.10.3 节，50 次模拟：\n")
cat(sprintf("    全样本上最优树桩的训练错误率平均 %.3f；5 折 CV 错误率平均 %.3f（原书约 50%%），标准差 %.3f，均值的标准误 %.3f\n",
            mean(res2[, "train"]), mean(res2[, "cv"]), sd(res2[, "cv"]), sd(res2[, "cv"]) / sqrt(50)))

## (3) 自助法估计量：1 近邻 + 无信息数据 ------------------------------------
N3 <- 50; P3 <- 5; B <- 200
boot_est <- function() {
  X <- matrix(rnorm(N3 * P3), N3, P3); y <- rep(0:1, each = N3 / 2)
  L <- matrix(NA, B, N3); inb <- matrix(FALSE, B, N3)
  for (b in 1:B) {
    id <- sample(N3, replace = TRUE); inb[b, unique(id)] <- TRUE
    pr <- as.integer(as.character(knn1(X[id, ], X, factor(y[id]))))
    L[b, ] <- pr != y
  }
  err <- 0                                           # 1 近邻的训练错误恒为 0
  boot <- mean(L)                                    # (7.54)
  e1 <- mean(sapply(1:N3, function(i) mean(L[!inb[, i], i])))   # (7.56)
  e632 <- 0.368 * err + 0.632 * e1                   # (7.57)
  p1 <- mean(y); q1 <- p1                            # 1 近邻：q1 = p1
  gam <- p1 * (1 - q1) + (1 - p1) * q1               # (7.59)
  R <- (e1 - err) / (gam - err)                      # (7.60)
  w <- 0.632 / (1 - 0.368 * R)                       # (7.61)
  c(boot = boot, e1 = e1, e632 = e632, e632p = (1 - w) * err + w * e1,
    frac_in = mean(inb))
}
res3 <- t(replicate(50, boot_est()))
cat(sprintf("\n(3) 7.11 节，N = %d、B = %d，50 个数据集的平均：\n", N3, B))
cat(sprintf("    自助样本含某一观测的比例 %.3f（式 (7.55)：1-(1-1/N)^N = %.3f）\n",
            mean(res3[, "frac_in"]), 1 - (1 - 1 / N3)^N3))
cat(sprintf("    Err_boot %.3f（原书约 0.184）  Err^(1) %.3f（0.5）  Err^(.632) %.3f（0.316）  Err^(.632+) %.3f（0.5）\n",
            mean(res3[, "boot"]), mean(res3[, "e1"]), mean(res3[, "e632"]), mean(res3[, "e632p"])))
cat("    注：(7.60) 的 R 在个别数据集上会略超过 1（Err^(1) 抽样波动高于 gamma=0.5），这里没有截断。\n")

dir.create("code/data", showWarnings = FALSE)
out <- rbind(
  data.frame(study = "7.10.2", method = "wrong", value = res1[, "wrong"]),
  data.frame(study = "7.10.2", method = "right", value = res1[, "right"]),
  data.frame(study = "7.10.3", method = "train", value = res2[, "train"]),
  data.frame(study = "7.10.3", method = "cv", value = res2[, "cv"]),
  data.frame(study = "7.11", method = "boot", value = res3[, "boot"]),
  data.frame(study = "7.11", method = "e1", value = res3[, "e1"]),
  data.frame(study = "7.11", method = "e632", value = res3[, "e632"]),
  data.frame(study = "7.11", method = "e632p", value = res3[, "e632p"]))
write.csv(out, "code/data/S07_cvsims.csv", row.names = FALSE)
