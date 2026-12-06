# 第 3 章 3.2–3.4 节：prostate 数据上的最小二乘、最优子集、岭回归与 lasso
# 数据：ElemStatLearn::prostate（原书表 3.1–3.3、图 3.5、3.7、3.8、3.10 所用的同一份数据）
# 运行：在 code/ 目录下 Rscript S03_prostate.R
# 输出：屏幕上的复现数字（与原书表 3.1–3.3 对照）；data/S03_*.csv 供 supfig_S03.py 画补充图

library(leaps)
library(lars)
e <- new.env()
load("../../common/data/ElemStatLearn/prostate.RData", envir = e)
d <- e$prostate
vars <- c("lcavol", "lweight", "age", "lbph", "svi", "lcp", "gleason", "pgg45")
dir.create("data", showWarnings = FALSE)

## 0. 预测变量标准化到单位方差（原书 3.2.1 节）。用全部 97 例的均值和标准差，
##    再按 train 列分成训练集 67 例、测试集 30 例（这样得到的系数与表 3.2 一致）
Xall <- scale(as.matrix(d[, vars]))
tr <- d$train
X <- Xall[tr, ];  y <- d$lpsa[tr]
Xt <- Xall[!tr, ]; yt <- d$lpsa[!tr]
N <- nrow(X); p <- ncol(X)
cat(sprintf("训练集 N = %d，测试集 %d，p = %d\n", N, nrow(Xt), p))

## 1. 表 3.1：预测变量间的相关系数（训练集）
cat("\n表 3.1 相关系数（训练集）：\n")
R <- cor(d[tr, vars]); R[upper.tri(R, diag = TRUE)] <- NA
print(round(R[-1, -8], 3), na.print = "")

## 2. 表 3.2：最小二乘，系数、标准误 (3.8)、Z 分数 (3.12)
X1 <- cbind(1, X)
XtX_inv <- solve(crossprod(X1))
beta <- drop(XtX_inv %*% crossprod(X1, y))            # 正规方程 (3.6)
res <- y - X1 %*% beta
sigma2 <- sum(res^2) / (N - p - 1)                    # 无偏估计 (3.8)
se <- sqrt(diag(XtX_inv) * sigma2)
tab32 <- cbind(Coef = beta, SE = se, Z = beta / se)
rownames(tab32) <- c("Intercept", vars)
cat("\n表 3.2：\n"); print(round(tab32, 2))
cat(sprintf("t_{%d} 分布的 0.975 分位数 = %.3f（原书 2.002）\n", N - p - 1, qt(0.975, N - p - 1)))

## 3. F 统计量 (3.13)、(3.16)：去掉表 3.2 中不显著的 age、lcp、gleason、pgg45
drop4 <- c("age", "lcp", "gleason", "pgg45")
keep <- setdiff(vars, drop4)
fit0 <- lm(y ~ X[, keep]); fit1 <- lm(y ~ X)
RSS0 <- sum(resid(fit0)^2); RSS1 <- sum(resid(fit1)^2)
p1 <- p + 1; p0 <- length(keep) + 1
F <- ((RSS0 - RSS1) / (p1 - p0)) / (RSS1 / (N - p1))
cat(sprintf("\nRSS0 = %.2f，RSS1 = %.2f（原书 32.81、29.43）\n", RSS0, RSS1))
cat(sprintf("F = %.2f，P 值 Pr(F_{%d,%d} > F) = %.2f（原书 1.67、0.17）\n",
            F, p1 - p0, N - p1, pf(F, p1 - p0, N - p1, lower.tail = FALSE)))

## 4. 测试误差：均值预测、最小二乘（原书 1.057、0.521）
te <- function(pred) mean((yt - pred)^2)
se_te <- function(pred) sd((yt - pred)^2) / sqrt(length(yt))
pred_ls <- cbind(1, Xt) %*% beta
cat(sprintf("\n测试误差：均值预测 %.3f；最小二乘 %.3f（标准误 %.3f）\n",
            te(mean(y)), te(pred_ls), se_te(pred_ls)))

## 5. 最优子集（3.3.1 节，图 3.5）：每个大小 k 下的全部子集的 RSS
allsub <- do.call(rbind, lapply(0:p, function(k) {
  if (k == 0) return(data.frame(k = 0, rss = sum((y - mean(y))^2), vars = ""))
  cmb <- combn(p, k)
  data.frame(k = k, rss = apply(cmb, 2, function(j) sum(resid(lm(y ~ X[, j]))^2)),
             vars = apply(cmb, 2, function(j) paste(vars[j], collapse = "+")))
}))
write.csv(allsub, "data/S03_allsubsets.csv", row.names = FALSE)
best <- allsub[ave(allsub$rss, allsub$k, FUN = min) == allsub$rss, ]
cat("\n各大小的最优子集：\n"); print(best, row.names = FALSE)
b2 <- coef(lm(y ~ X[, c("lcavol", "lweight")]))
pred_bs <- cbind(1, Xt[, c("lcavol", "lweight")]) %*% b2
cat(sprintf("最优子集（lcavol、lweight）系数 %s；测试误差 %.3f（标准误 %.3f）\n",
            paste(round(b2, 3), collapse = ", "), te(pred_bs), se_te(pred_bs)))

## 6. 岭回归（3.4.1 节）：中心化后用 SVD，式 (3.47)、(3.50)
xm <- colMeans(X); Xc <- sweep(X, 2, xm)
sv <- svd(Xc); dj <- sv$d
df_ridge <- function(lam) sum(dj^2 / (dj^2 + lam))
lam_of_df <- function(df) uniroot(function(l) df_ridge(l) - df, c(1e-8, 1e6))$root
ridge_beta <- function(lam) drop(sv$v %*% (dj / (dj^2 + lam) * crossprod(sv$u, y - mean(y))))
lam5 <- lam_of_df(5)
br <- ridge_beta(lam5); b0r <- mean(y) - sum(xm * br)
pred_r <- b0r + Xt %*% br
cat(sprintf("\n训练集 y 的均值 %.3f（表 3.3 岭回归、PLS 列的截距即此值：输入按训练集中心化后 beta0 = ybar）\n", mean(y)))
cat(sprintf("岭回归 df = 5 时 lambda = %.3f；系数 %s\n截距 %.3f；测试误差 %.3f（标准误 %.3f）\n",
            lam5, paste(round(br, 3), collapse = ", "), b0r, te(pred_r), se_te(pred_r)))
cat("中心化训练集 X 的奇异值 d_j：", round(dj, 3), "\n")
# 供补充图：收缩因子 d_j^2/(d_j^2+lambda) 和系数剖面随 df(lambda) 变化
lam_grid <- exp(seq(log(1e-3), log(1e4), length.out = 400))
write.csv(data.frame(lambda = lam_grid, df = sapply(lam_grid, df_ridge),
                     t(sapply(lam_grid, function(l) dj^2 / (dj^2 + l)))),
          "data/S03_ridge_shrink.csv", row.names = FALSE)
write.csv(data.frame(j = seq_along(dj), d = dj, v = sv$v), "data/S03_svd.csv", row.names = FALSE)

## 7. lasso（3.4.2 节）：用 lars 求整条路径，取收缩因子 s = 0.36（表 3.3、图 3.10）
fit_l <- lars(X, y, type = "lasso", normalize = FALSE)
bl <- drop(predict(fit_l, s = 0.36, type = "coefficients", mode = "fraction")$coefficients)
b0l <- mean(y) - sum(xm * bl)
pred_l <- b0l + Xt %*% bl
cat(sprintf("\nlasso s = 0.36：系数 %s\n截距 %.3f；测试误差 %.3f（标准误 %.3f）\n",
            paste(round(bl, 3), collapse = ", "), b0l, te(pred_l), se_te(pred_l)))

## 7b. 给补充图用的标准化数据（全部 97 例标准化，train 列区分训练集）
write.csv(data.frame(Xall, lpsa = d$lpsa, train = tr), "data/S03_prostate_std.csv", row.names = FALSE)

## 8. 子集选择的不稳定（补充图与延伸框用）：训练集自助重抽 500 次，
##    每次用 AIC 做向后逐步选择（step()），记录选中哪些变量
set.seed(2026)
B <- 500
dtr <- data.frame(X, lpsa = y)
ridge_fit <- function(Xb, yb, lam) {          # 中心化后的岭回归，式 (3.44)
  xm <- colMeans(Xb); Xc <- sweep(Xb, 2, xm)
  drop(solve(crossprod(Xc) + diag(lam, ncol(Xb)), crossprod(Xc, yb - mean(yb))))
}
boot <- replicate(B, {
  i <- sample(N, replace = TRUE)
  f <- step(lm(lpsa ~ ., data = dtr[i, ]), direction = "backward", trace = 0)
  b_step <- setNames(rep(0, p), vars); cf <- coef(f)[-1]; b_step[names(cf)] <- cf
  c(vars %in% attr(terms(f), "term.labels"), b_step, ridge_fit(X[i, ], y[i], lam5),
    coef(lm(lpsa ~ ., data = dtr[i, ]))[-1])
})
sel <- t(boot[1:p, ]) == 1
colnames(sel) <- vars
write.csv(data.frame(rep = rep(1:B, each = p), var = vars,
                     step = as.vector(boot[p + 1:p, ]), ridge = as.vector(boot[2 * p + 1:p, ]),
                     ls = as.vector(boot[3 * p + 1:p, ])),
          "data/S03_boot_coef.csv", row.names = FALSE)
full_sel <- vars %in% attr(terms(step(lm(lpsa ~ ., data = dtr), direction = "backward", trace = 0)), "term.labels")
cat("\n原训练集上 AIC 向后逐步选中：", vars[full_sel], "\n")
cat("自助样本中各变量被选中的比例：\n"); print(round(colMeans(sel), 2))
pat <- apply(sel, 1, function(r) paste(vars[r], collapse = "+"))
tp <- sort(table(pat), decreasing = TRUE)
cat(sprintf("%d 次自助中出现 %d 种不同的变量组合；最常见的 5 种：\n", B, length(tp)))
print(head(tp, 5))
cat(sprintf("与原训练集选出的组合完全相同的比例：%.2f\n",
            mean(pat == paste(vars[full_sel], collapse = "+"))))
write.csv(data.frame(var = vars, freq = colMeans(sel), full = full_sel),
          "data/S03_boot_select.csv", row.names = FALSE)
write.csv(data.frame(pattern = names(tp), n = as.integer(tp)), "data/S03_boot_patterns.csv",
          row.names = FALSE)

## 9. 检验后估计的偏倚（Steyerberg 2019，11.4.2 节，图 11.1 的数字）：
##    真值 mu = 1、标准误 0.5 的正态估计量，只在 |估计/SE| 超过临界值时保留
mu <- 1; s <- 0.5
for (a in c(0.5, 0.05, 0.01, 0.001)) {
  z <- qnorm(1 - a / 2) * s
  keep <- pnorm(-z, mu, s) + pnorm(z, mu, s, lower.tail = FALSE)
  m <- (integrate(function(b) b * dnorm(b, mu, s), z, Inf)$value +
        integrate(function(b) b * dnorm(b, mu, s), -Inf, -z)$value) / keep
  cat(sprintf("p < %-5g 保留比例 %.2f，保留者的平均估计 %.3f（偏倚 %+.0f%%）\n", a, keep, m, 100 * (m - mu)))
}
