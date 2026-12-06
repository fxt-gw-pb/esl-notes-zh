# 第 2 章 2.3–2.4 节：模拟混合数据上的最小二乘、k 近邻与贝叶斯分类器
# 数据：ElemStatLearn::mixture.example（原书 Figure 2.1–2.5 所用的同一份数据）
# 运行：在 code/ 目录下 Rscript ch2_mixture.R
# 输出：屏幕上的复现数字；data/ch2_*.csv 供 supfig_ch2.py 画补充图

library(class)
e <- new.env()
load("../../common/data/ElemStatLearn/mixture.example.RData", envir = e)
m <- e$mixture.example
x <- m$x; y <- m$y                     # 200 个训练点，y = 1 为 ORANGE，y = 0 为 BLUE
xnew <- m$xnew                         # 69 × 99 的网格
dir.create("data", showWarnings = FALSE)

## 1. 最小二乘：Y = beta0 + beta1 X1 + beta2 X2，Y > 0.5 判为 ORANGE  (式 2.7)
X <- cbind(1, x)
beta <- solve(t(X) %*% X, t(X) %*% y)  # 正规方程 (2.6)
cat("最小二乘系数 beta:", round(beta, 4), "\n")
err_train_ls <- mean((X %*% beta > 0.5) != y)

## 2. k 近邻：Y-hat 为最近 k 个点的 y 平均 (式 2.8)，> 0.5 判为 ORANGE
knn_err_train <- function(k) mean((as.integer(as.character(knn(x, x, y, k = k))) != y))
err_train_15 <- knn_err_train(15); err_train_1 <- knn_err_train(1)

## 3. 贝叶斯错误率：网格上的 Pr(ORANGE | x) 和边际密度都已给出
area <- diff(m$px1[1:2]) * diff(m$px2[1:2])
bayes_grid <- sum(pmin(m$prob, 1 - m$prob) * m$marginal) * area / sum(m$marginal * area)

## 4. 按原书 2.3.3 节的生成方式另抽 10000 个测试点
##    每类 10 个均值已给出（means 的前 10 行为 BLUE、后 10 行为 ORANGE）；
##    每个点先等概率选一个均值 m_k，再从 N(m_k, I/5) 抽取。
set.seed(2026)
n_test <- 10000
cls <- rep(0:1, each = n_test / 2)
k_idx <- sample(1:10, n_test, replace = TRUE) + 10 * cls
xt <- m$means[k_idx, ] + matrix(rnorm(2 * n_test, sd = sqrt(1 / 5)), ncol = 2)
err_test_ls <- mean((cbind(1, xt) %*% beta > 0.5) != cls)
# 贝叶斯分类器在测试点上的错误率：用真实的混合密度直接算 Pr(ORANGE | x)
dens <- function(pt, rows) rowMeans(sapply(rows, function(j)
  dnorm(pt[, 1], m$means[j, 1], sqrt(1 / 5)) * dnorm(pt[, 2], m$means[j, 2], sqrt(1 / 5))))
p_or <- dens(xt, 11:20) / (dens(xt, 11:20) + dens(xt, 1:10))
err_test_bayes <- mean((p_or > 0.5) != cls)

## 5. Figure 2.4：k 取 151 到 1，训练误差与测试误差随自由度 N/k 的变化
ks <- c(151, 101, 69, 45, 31, 21, 11, 7, 5, 3, 1)
curve <- t(sapply(ks, function(k) c(
  k = k, df = 200 / k,
  train = mean(as.integer(as.character(knn(x, x, y, k = k))) != y),
  test = mean(as.integer(as.character(knn(x, xt, y, k = k))) != cls))))
write.csv(curve, "data/ch2_knn_curve.csv", row.names = FALSE)

cat(sprintf("训练误差：最小二乘 %.3f，15-NN %.3f，1-NN %.3f\n", err_train_ls, err_train_15, err_train_1))
cat(sprintf("测试误差（10000 点）：最小二乘 %.3f，15-NN %.3f，1-NN %.3f，贝叶斯 %.3f\n",
            err_test_ls, mean(as.integer(as.character(knn(x, xt, y, k = 15))) != cls),
            curve[ks == 1, "test"], err_test_bayes))
cat(sprintf("贝叶斯错误率（网格积分）%.3f\n", bayes_grid))
print(round(curve, 3))

## 6. 给补充图用：训练数据、网格上的真实 Pr(ORANGE|x)、各方法在网格上的预测
write.csv(data.frame(x1 = x[, 1], x2 = x[, 2], y = y), "data/ch2_train.csv", row.names = FALSE)
write.csv(data.frame(x1 = m$means[, 1], x2 = m$means[, 2], cls = rep(0:1, each = 10)),
          "data/ch2_means.csv", row.names = FALSE)
knn_prob <- function(k) { # 网格上近邻中 ORANGE 的比例（即式 2.8 的 Y-hat）
  f <- knn(x, xnew, y, k = k, prob = TRUE)
  p <- attr(f, "prob"); ifelse(f == "1", p, 1 - p)
}
write.csv(data.frame(x1 = xnew[, 1], x2 = xnew[, 2], prob = m$prob, marginal = m$marginal,
                     ls = as.vector(cbind(1, xnew) %*% beta),
                     knn15 = knn_prob(15), knn1 = knn_prob(1)),
          "data/ch2_grid.csv", row.names = FALSE)
