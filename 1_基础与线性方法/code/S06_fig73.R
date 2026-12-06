# S06：复现 ESL 图 7.3 上排（回归、平方误差）的期望预测误差、偏倚平方与方差
# 设定（7.3.1 节）：N = 80，X ~ Uniform[0,1]^20，Y 无噪声。
#   左：Y = 1(X1 > 1/2)，k 近邻回归；右：Y = 1(X1 + … + X10 > 5)，大小为 p 的最优子集线性回归。
# 运行：Rscript code/S06_fig73.R（约 1 分钟）
suppressMessages(library(leaps))
set.seed(2025)
R <- 100; N <- 80; P <- 20; M <- 500
Xte <- matrix(runif(M * P), M, P)
f_knn <- function(X) as.numeric(X[, 1] > 0.5)
f_lin <- function(X) as.numeric(rowSums(X[, 1:10]) > 5)
ks <- c(50, 40, 30, 20, 10, 5, 3, 1); ps <- c(1, 2, 5, 8, 11, 14, 17, 20)
pk <- array(0, c(R, M, length(ks))); pl <- array(0, c(R, M, length(ps)))
for (r in 1:R) {
  X <- matrix(runif(N * P), N, P)
  y1 <- f_knn(X); D <- as.matrix(dist(rbind(Xte, X)))[1:M, M + (1:N)]
  ord <- t(apply(D, 1, order))
  for (j in seq_along(ks)) pk[r, , j] <- rowMeans(matrix(y1[ord[, 1:ks[j]]], M))
  y2 <- f_lin(X); rs <- summary(regsubsets(X, y2, nvmax = P, method = "exhaustive"))$which
  for (j in seq_along(ps)) {
    v <- which(rs[ps[j], -1]); b <- lm.fit(cbind(1, X[, v, drop = FALSE]), y2)$coef
    pl[r, , j] <- cbind(1, Xte[, v, drop = FALSE]) %*% b
  }
}
dec <- function(pred, f0) {
  m <- apply(pred, c(2, 3), mean); v <- apply(pred, c(2, 3), var)
  rbind(EPE = colMeans((sweep(pred, 2, f0))^2, dims = 2), bias2 = colMeans((m - f0)^2), var = colMeans(v))
}
a <- dec(pk, f_knn(Xte)); colnames(a) <- paste0("k=", ks)
b <- dec(pl, f_lin(Xte)); colnames(b) <- paste0("p=", ps)
cat("k 近邻回归（图 7.3 左上）：\n"); print(round(a, 3))
cat("\n最优子集线性回归（图 7.3 右上）：\n"); print(round(b, 3))
