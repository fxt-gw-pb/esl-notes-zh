# S07：为两张补充图生成数据（画图在 code/supfig_S07.py）。
# 设定同图 7.3 右上“reg/linear”：X ~ Uniform[0,1]^20，Y = 1(X1 + … + X10 > 5)（无噪声），
# 学习方法固定为“大小为 10 的最优子集线性回归”（每次拟合都重新做最优子集选择），平方误差。
#   (1) 学习曲线：训练集大小 n 从 25 到 200，各 200 个训练集，Err(n) = 平均测试误差。
#   (2) N = 80 的 200 个训练集：Err_T、K = 2/5/10/80 折 CV，以及一个 200 例的独立外部验证集上的误差。
# 运行：Rscript code/S07_supfig_data.R（约 1 分钟）；输出 code/data/S07_learning_curve.csv、S07_kfold.csv。
suppressMessages(library(leaps))
set.seed(710)
P <- 20; PSIZE <- 10; M <- 5000
f_lin <- function(X) as.numeric(rowSums(X[, 1:10]) > 5)
runifX <- function(n) matrix(runif(n * P), n, P)
Xte <- runifX(M); yte <- f_lin(Xte)

fit10 <- function(X, y) {               # 大小为 10 的最优子集 + 最小二乘，返回预测函数
  v <- which(summary(regsubsets(X, y, nvmax = PSIZE, method = "exhaustive"))$which[PSIZE, -1])
  b <- lm.fit(cbind(1, X[, v, drop = FALSE]), y)$coef
  function(Xn) drop(cbind(1, Xn[, v, drop = FALSE]) %*% b)
}
cvK <- function(X, y, K) {
  n <- nrow(X); fold <- if (K == n) 1:n else sample(rep(1:K, length.out = n)); e <- 0
  for (k in 1:K) { te <- fold == k; f <- fit10(X[!te, ], y[!te])
    e <- e + sum((y[te] - f(X[te, , drop = FALSE]))^2) }
  e / n
}

## (1) 学习曲线
ns <- c(25, 30, 40, 50, 64, 72, 79, 80, 100, 120, 160, 200)
lc <- t(sapply(ns, function(n) {
  e <- replicate(200, { X <- runifX(n); f <- fit10(X, f_lin(X)); mean((yte - f(Xte))^2) })
  c(n = n, Err = mean(e), se = sd(e) / sqrt(length(e)))
}))
dir.create("code/data", showWarnings = FALSE)
write.csv(lc, "code/data/S07_learning_curve.csv", row.names = FALSE)
cat("(1) 学习曲线 Err(n)：\n"); print(round(lc, 4))

## (2) N = 80：各种 K 的 CV、Err_T、外部验证
N <- 80; R <- 200; NEXT <- 200
res <- t(replicate(R, {
  X <- runifX(N); y <- f_lin(X); f <- fit10(X, y)
  Xe <- runifX(NEXT)
  c(ErrT = mean((yte - f(Xte))^2), ext = mean((f_lin(Xe) - f(Xe))^2),
    CV2 = cvK(X, y, 2), CV5 = cvK(X, y, 5), CV10 = cvK(X, y, 10), CVN = cvK(X, y, N))
}))
write.csv(res, "code/data/S07_kfold.csv", row.names = FALSE)
cat("\n(2) N = 80，200 个训练集：\n")
d <- sweep(res[, c("CV2", "CV5", "CV10", "CVN")], 1, res[, "ErrT"])
print(round(rbind(mean = colMeans(res), sd = apply(res, 2, sd)), 4))
cat("CV_K - Err_T：均值、标准差、均方根\n")
print(round(rbind(bias = colMeans(d), sd = apply(d, 2, sd), rmse = sqrt(colMeans(d^2))), 4))
cat(sprintf("与 Err_T 的相关：CV10 %.2f，CVN %.2f，外部验证（%d 例）%.2f\n",
            cor(res[, "CV10"], res[, "ErrT"]), cor(res[, "CVN"], res[, "ErrT"]), NEXT,
            cor(res[, "ext"], res[, "ErrT"])))
