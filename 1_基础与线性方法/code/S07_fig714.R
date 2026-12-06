# S07：复现 ESL 图 7.14、7.15（7.12 节）：交叉验证估计的是条件误差 Err_T 还是期望误差 Err？
# 设定同图 7.3 右上（“reg/linear”，见 S06_fig73.R）：N = 80，X ~ Uniform[0,1]^20，
#   Y = 1(X1 + … + X10 > 5)（无噪声），大小为 p 的最优子集线性回归，平方误差；100 个训练集。
# 对每个训练集算：Err_T(p)（5000 个测试点）、10 折 CV(p)、留一 CV(p)；每折都重新做最优子集选择。
# 运行：Rscript code/S07_fig714.R（约 1 分钟）；逐训练集结果存 code/data/S07_fig714.csv 供补充图用。
suppressMessages(library(leaps))
set.seed(714)
R <- 100; N <- 80; P <- 20; M <- 5000
f_lin <- function(X) as.numeric(rowSums(X[, 1:10]) > 5)
Xte <- matrix(runif(M * P), M, P); yte <- f_lin(Xte)

# 在 (Xtr, ytr) 上做最优子集，返回 p = 1..P 的模型在 (Xv, yv) 上的平方误差（向量，长 P）
subset_err <- function(Xtr, ytr, Xv, yv) {
  w <- summary(regsubsets(Xtr, ytr, nvmax = P, method = "exhaustive"))$which
  sapply(1:P, function(p) {
    v <- which(w[p, -1]); b <- lm.fit(cbind(1, Xtr[, v, drop = FALSE]), ytr)$coef
    mean((yv - cbind(1, Xv[, v, drop = FALSE]) %*% b)^2)
  })
}
cv_err <- function(X, y, K) {
  fold <- if (K == N) 1:N else sample(rep(1:K, length.out = N))
  e <- matrix(0, K, P)
  for (k in 1:K) { te <- fold == k
    e[k, ] <- subset_err(X[!te, ], y[!te], X[te, , drop = FALSE], y[te]) * sum(te) }
  colSums(e) / N
}
ErrT <- CV10 <- CVN <- matrix(NA, R, P)
for (r in 1:R) {
  X <- matrix(runif(N * P), N, P); y <- f_lin(X)
  ErrT[r, ] <- subset_err(X, y, Xte, yte)
  CV10[r, ] <- cv_err(X, y, 10)
  CVN[r, ] <- cv_err(X, y, N)
}
Err <- colMeans(ErrT)
tab <- rbind(Err = Err, E_CV10 = colMeans(CV10), E_CVN = colMeans(CVN),
             `E|CV10-Err|` = colMeans(abs(sweep(CV10, 2, Err))),
             `E|CV10-ErrT|` = colMeans(abs(CV10 - ErrT)),
             `E|CVN-ErrT|` = colMeans(abs(CVN - ErrT)),
             `sd(ErrT)` = apply(ErrT, 2, sd),
             `cor(CV10,ErrT)` = sapply(1:P, function(p) cor(CV10[, p], ErrT[, p])),
             `cor(CVN,ErrT)` = sapply(1:P, function(p) cor(CVN[, p], ErrT[, p])))
colnames(tab) <- paste0("p=", 1:P)
cat("图 7.14、7.15（100 个训练集）：\n")
print(round(tab[, c(1, 2, 5, 8, 10, 12, 15, 20)], 3))
cat(sprintf("\n相关为负的 p 的个数（共 20 个）：10 折 %d，留一 %d\n",
            sum(tab["cor(CV10,ErrT)", ] < 0), sum(tab["cor(CVN,ErrT)", ] < 0)))
cat(sprintf("Err(p) 在 p = %d 处最小；p = 10 时 E|CV10-ErrT| = %.3f，E|CVN-ErrT| = %.3f\n",
            which.min(Err), tab["E|CV10-ErrT|", 10], tab["E|CVN-ErrT|", 10]))

cat("\n全部 20 个子集大小：\n"); print(round(tab[c("cor(CV10,ErrT)", "cor(CVN,ErrT)", "sd(ErrT)"), ], 2))
dir.create("code/data", showWarnings = FALSE)
long <- do.call(rbind, lapply(1:P, function(p)
  data.frame(p = p, set = 1:R, ErrT = ErrT[, p], CV10 = CV10[, p], CVN = CVN[, p])))
write.csv(long, "code/data/S07_fig714.csv", row.names = FALSE)
