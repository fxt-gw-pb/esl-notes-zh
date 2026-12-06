# S02：复现 ESL 2.5 节维数灾难的几个数字（式 (2.24)、图 2.7、图 2.8、图 2.9）
# 运行：Rscript code/S02_curse.R（约 1 分钟）
set.seed(2025)
R <- 2000                      # 每个维数重复模拟的次数

# ---- 式 (2.24)：单位球内 N 个均匀点，原点到最近点距离的中位数 ----
d_med <- function(p, N) (1 - 0.5^(1 / N))^(1 / p)
cat(sprintf("d(10, 500) = %.3f（原书：约 0.52）\n", d_med(10, 500)))
# 蒙特卡罗核对：球内均匀点的半径分布 P(||X|| <= r) = r^p，所以 ||X|| = U^(1/p)
mc <- replicate(R, min(runif(500)^(1 / 10)))
cat(sprintf("模拟的中位数 = %.3f\n", median(mc)))

# ---- 图 2.7、2.8：[-1,1]^p 上 1000 个均匀点，1 近邻在 x0 = 0 处的估计 ----
nn_at0 <- function(p, N, f) {
  yhat <- replicate(R, {
    X <- matrix(runif(N * p, -1, 1), N, p)
    i <- which.min(rowSums(X^2))
    c(f(X[i, , drop = FALSE]), sqrt(sum(X[i, ]^2)))
  })
  est <- yhat[1, ]
  f0 <- f(matrix(0, 1, p))
  c(mse = mean((est - f0)^2), bias2 = (mean(est) - f0)^2, var = var(est),
    far = mean(yhat[2, ] > 0.5))
}
f27 <- function(X) exp(-8 * rowSums(X^2))
f28 <- function(X) 0.5 * (X[, 1] + 1)^3
tab27 <- t(sapply(1:10, nn_at0, N = 1000, f = f27))
tab28 <- t(sapply(1:10, nn_at0, N = 1000, f = f28))
cat("\n图 2.7（f = exp(-8||x||^2)）：\n"); print(round(tab27, 3))
cat("\n图 2.8（f = (x1 + 1)^3 / 2）：\n"); print(round(tab28[, 1:3], 3))

# ---- 图 2.9：N = 500，Y = f(X) + e，e ~ N(0,1)；x0 = 0 处 1 近邻与最小二乘的 EPE 之比 ----
epe_ratio <- function(p, f) {
  se <- replicate(R, {
    X <- matrix(runif(500 * p, -1, 1), 500, p)
    y <- f(X) + rnorm(500)
    nn <- y[which.min(rowSums(X^2))]
    ols <- coef(lm.fit(cbind(1, X), y))[1]          # x0 = 0 处的预测就是截距
    f0 <- f(matrix(0, 1, p))
    c((nn - f0)^2, (ols - f0)^2)
  })
  (1 + mean(se[1, ])) / (1 + mean(se[2, ]))         # EPE = sigma^2 + E(yhat - f(x0))^2
}
lin <- sapply(1:10, epe_ratio, f = function(X) X[, 1])
cub <- sapply(1:10, epe_ratio, f = f28)
cat("\n图 2.9 EPE 比（1 近邻 / 最小二乘）：\n")
print(round(rbind(linear = lin, cubic = cub), 2))
