# S10：复现 ESL 6.8 节图 6.17 的两成分 Gaussian 混合（SAheart 的 age，EM，不用 CHD 标签）
# 以及正文的 2x2 表与 32% 错误率。只用基础 R。
load("../../common/data/ElemStatLearn/SAheart.RData")
x <- SAheart$age; chd <- SAheart$chd; N <- length(x)

em2 <- function(x, mu, s2, a, tol = 1e-10, maxit = 5000) {
  ll_old <- -Inf
  for (it in seq_len(maxit)) {
    d1 <- a * dnorm(x, mu[1], sqrt(s2[1])); d2 <- (1 - a) * dnorm(x, mu[2], sqrt(s2[2]))
    r2 <- d2 / (d1 + d2)                      # 式 (6.33) 的 r_i2
    ll <- sum(log(d1 + d2))
    if (ll - ll_old < tol) break
    ll_old <- ll
    a  <- mean(1 - r2)
    mu <- c(sum((1 - r2) * x) / sum(1 - r2), sum(r2 * x) / sum(r2))
    s2 <- c(sum((1 - r2) * (x - mu[1])^2) / sum(1 - r2), sum(r2 * (x - mu[2])^2) / sum(r2))
  }
  list(mu = mu, s2 = s2, alpha = c(a, 1 - a), r2 = r2, loglik = ll, iter = it)
}

# 多个起点，取对数似然最大者
starts <- expand.grid(m1 = c(25, 35, 45), m2 = c(50, 58, 62))
fits <- lapply(seq_len(nrow(starts)), function(k)
  em2(x, c(starts$m1[k], starts$m2[k]), c(100, 20), 0.6))
best <- fits[[which.max(sapply(fits, `[[`, "loglik"))]]
cat(sprintf("mu = %.1f, %.1f; Sigma = %.1f, %.1f; alpha = %.2f, %.2f; loglik = %.2f; iter = %d\n",
            best$mu[1], best$mu[2], best$s2[1], best$s2[2], best$alpha[1], best$alpha[2],
            best$loglik, best$iter))
cat("各起点的对数似然：", round(sapply(fits, `[[`, "loglik"), 3), "\n")

delta <- as.integer(best$r2 > 0.5)
tab <- table(CHD = factor(chd, labels = c("No", "Yes")), delta = delta)
print(tab)
cat(sprintf("混合模型错误率 = %.3f\n", mean(delta != chd)))

# 正文：只用 age 的线性 logistic 回归，同样的错误率
g <- glm(chd ~ age, family = binomial, data = SAheart)
cat(sprintf("logistic(age) 错误率 = %.3f\n", mean((fitted(g) > 0.5) != chd)))
cat(sprintf("r_i2 > 0.5 对应的 age 阈值约 %.1f 岁；logistic p = 0.5 对应 age = %.1f 岁\n",
            min(x[delta == 1]), -coef(g)[1] / coef(g)[2]))

# 导出补充图用的数据（supfig_S10.py 读取）
write.csv(SAheart[, c("sbp", "age", "chd")], "data/S10_saheart.csv", row.names = FALSE)
