# S11：复现 ESL 8.5.1 节两成分高斯混合的 EM（表 8.1 数据、表 8.2、图 8.5–8.6）和 8.6 节的 Gibbs 抽样（算法 8.4、图 8.8）。
# 记号同原书：γ_i 是第 i 个观测属于成分 2 的责任，π 是成分 2 的比例。
# 运行：Rscript code/S11_em.R（几秒）；逐次迭代结果存 code/data/S11_em_path.csv、S11_gibbs.csv 供补充图用。
y <- c(-0.39, 0.12, 0.94, 1.67, 1.76, 2.44, 3.72, 4.28, 4.92, 5.53,
        0.06, 0.48, 1.01, 1.68, 1.80, 3.25, 4.12, 4.60, 5.28, 6.22)
N <- length(y)
loglik <- function(th) sum(log((1 - th["pi"]) * dnorm(y, th["mu1"], sqrt(th["s1"])) +
                                th["pi"] * dnorm(y, th["mu2"], sqrt(th["s2"]))))
em <- function(th, iters = 20) {
  path <- data.frame()
  for (it in 1:iters) {
    p1 <- (1 - th["pi"]) * dnorm(y, th["mu1"], sqrt(th["s1"]))
    p2 <- th["pi"] * dnorm(y, th["mu2"], sqrt(th["s2"]))
    g <- p2 / (p1 + p2)                                        # (8.42) E 步
    th["mu1"] <- sum((1 - g) * y) / sum(1 - g)                 # M 步
    th["s1"]  <- sum((1 - g) * (y - th["mu1"])^2) / sum(1 - g)
    th["mu2"] <- sum(g * y) / sum(g)
    th["s2"]  <- sum(g * (y - th["mu2"])^2) / sum(g)
    th["pi"]  <- mean(g)
    path <- rbind(path, data.frame(iter = it, t(th), loglik = loglik(th)))
  }
  path
}
v0 <- mean((y - mean(y))^2)                                    # 原书：初始方差取总体样本方差（除以 N）
# 原书做法：随机取两个 y_i 作初始均值；这里穷举所有有序对 (i, j)，看能到达哪些局部极大
starts <- expand.grid(i = 1:N, j = 1:N); starts <- starts[starts$i != starts$j, ]
fin <- t(apply(starts, 1, function(s) {
  p <- em(c(mu1 = y[s[1]], s1 = v0, mu2 = y[s[2]], s2 = v0, pi = 0.5), 1000)
  esc <- which(p$loglik > -39)[1]                              # 第一次超过 -39 的迭代
  c(unlist(p[nrow(p), -1]), ll30 = p$loglik[30], esc = esc)
}))
fin <- as.data.frame(fin)
fin$hi <- fin$mu1 > fin$mu2                                    # 原书标号：成分 1 在右（均值大）
cat("(1) 380 个起点（所有有序的一对 y_i）跑 1000 次迭代后的终点：\n")
key <- with(fin, paste(sprintf("%.2f", pmax(mu1, mu2)), sprintf("%.2f", pmin(mu1, mu2))))
print(sort(table(key), decreasing = TRUE)[1:min(5, length(unique(key)))])
best <- fin[which.max(fin$loglik), ]
cat(sprintf("对数似然最大的终点：mu1 = %.2f, s1 = %.2f, mu2 = %.2f, s2 = %.2f, pi = %.3f, loglik = %.2f\n",
            best$mu1, best$s1, best$mu2, best$s2, best$pi, best$loglik))
cat(sprintf("    原书：mu1 = 4.62, s1 = 0.87, mu2 = 1.06, s2 = 0.77, pi = 0.546，代入得对数似然 %.3f（收敛值 %.3f）\n",
            loglik(c(mu1 = 4.62, s1 = 0.87, mu2 = 1.06, s2 = 0.77, pi = 0.546)), best$loglik))
cat(sprintf("    （上表按 max/min 合并了标号：%d 个起点终点 mu1 > mu2，与原书标号一致；其余 %d 个是两成分互换的同一个解）\n",
            sum(fin$hi), sum(!fin$hi)))
cat(sprintf("    方差都大于 0.5 的终点占 %.0f%%；终点的对数似然范围 %.2f 到 %.2f\n",
            100 * mean(fin$s1 > 0.5 & fin$s2 > 0.5), min(fin$loglik), max(fin$loglik)))
slow <- fin$ll30 < -39
cat(sprintf("    其中 %d 个起点第 30 次迭代时还停在约 %.2f 的平台上（鞍点附近，不是局部极大），到第 %d–%d 次迭代才爬升到 -39 以上\n",
            sum(slow), median(fin$ll30[slow]), min(fin$esc[slow]), max(fin$esc[slow])))

# 表 8.2 的轨迹：在到达最优解且标号与原书一致（成分 1 在右）的起点中，找第 20 次迭代 pi 最接近 0.546、第 1 次最接近 0.485 的
ok <- which(fin$hi & abs(fin$mu1 - best$mu1) < 0.01)
sc <- sapply(ok, function(k) { s <- starts[k, ]
  p <- em(c(mu1 = y[s$i], s1 = v0, mu2 = y[s$j], s2 = v0, pi = 0.5), 20)
  sum((p$pi[c(1, 5, 10, 15, 20)] - c(0.485, 0.493, 0.523, 0.544, 0.546))^2) })
s <- starts[ok[which.min(sc)], ]
path <- em(c(mu1 = y[s$i], s1 = v0, mu2 = y[s$j], s2 = v0, pi = 0.5), 20)
cat(sprintf("\n(2) 表 8.2：起点 mu1 = y[%d] = %.2f，mu2 = y[%d] = %.2f 时，第 1/5/10/15/20 次迭代的 pi：\n",
            s$i, y[s$i], s$j, y[s$j]))
cat("    ", sprintf("%.3f", path$pi[c(1, 5, 10, 15, 20)]), "（原书 0.485 0.493 0.523 0.544 0.546）\n")
cat(sprintf("    图 8.6：对数似然从第 1 次的 %.2f 升到第 20 次的 %.2f（原书约 −44.5 到 −39）；逐次是否单调不降：%s\n",
            path$loglik[1], path$loglik[20], all(diff(path$loglik) >= -1e-10)))
cat(sprintf("    第 20 次迭代的估计：mu1 = %.2f, s1 = %.2f, mu2 = %.2f, s2 = %.2f, pi = %.3f（原书给的“最终估计”与此对应，尚未完全收敛）\n",
            path$mu1[20], path$s1[20], path$mu2[20], path$s2[20], path$pi[20]))
dir.create("code/data", showWarnings = FALSE)
write.csv(path, "code/data/S11_em_path.csv", row.names = FALSE)

# (3) 似然无界：mu1 取某个 y_i、s1 -> 0
th <- unlist(best[c("mu1", "s1", "mu2", "s2", "pi")])
cat(sprintf("\n(3) 似然无界：成分 2 取全体数据的均值和方差、比例 0.9，成分 1 是放在 y[1] = %.2f 上的尖峰（比例 0.1），s1 变小时的对数似然（最优解为 %.2f）：\n",
            y[1], best$loglik))
for (s1 in c(1, 1e-2, 1e-4, 1e-8, 1e-16)) {
  t2 <- c(mu1 = y[1], s1 = s1, mu2 = mean(y), s2 = v0, pi = 0.9)
  cat(sprintf("    s1 = %-6g  loglik = %.2f\n", s1, loglik(t2))) }

# (4) Gibbs 抽样（算法 8.4）：方差和 pi 固定在极大似然值，只抽两个均值
gibbs <- function(T = 5000, post_var = c("原书", "平坦先验")) {
  post_var <- match.arg(post_var)
  mu <- c(th["mu1"], th["mu2"]); out <- matrix(NA, T, 3)
  for (t in 1:T) {
    p1 <- (1 - th["pi"]) * dnorm(y, mu[1], sqrt(th["s1"])); p2 <- th["pi"] * dnorm(y, mu[2], sqrt(th["s2"]))
    D <- rbinom(N, 1, p2 / (p1 + p2))
    n1 <- sum(1 - D); n2 <- sum(D)
    m1 <- if (n1 > 0) sum((1 - D) * y) / n1 else mean(y); m2 <- if (n2 > 0) sum(D * y) / n2 else mean(y)
    v1 <- th["s1"] / if (post_var == "原书") 1 else max(n1, 1)
    v2 <- th["s2"] / if (post_var == "原书") 1 else max(n2, 1)
    mu <- c(rnorm(1, m1, sqrt(v1)), rnorm(1, m2, sqrt(v2)))
    out[t, ] <- c(mu, mean(D))
  }
  colnames(out) <- c("mu1", "mu2", "propD"); out
}
set.seed(88)
g1 <- gibbs(5000, "原书"); g2 <- gibbs(5000, "平坦先验")
cat("\n(4) Gibbs 抽样 5000 次（去掉前 200 次）：\n")
for (nm in c("原书", "平坦先验")) { g <- if (nm == "原书") g1 else g2; g <- g[-(1:200), ]
  cat(sprintf("    %s：mu1 均值 %.2f、标准差 %.2f；mu2 均值 %.2f、标准差 %.2f；类 2 比例均值 %.3f；mu1 < mu2 的比例 %.3f\n",
      if (nm == "原书") "按原书 N(mu_hat, sigma_hat^2) 抽均值" else "按平坦先验的条件后验 N(mu_hat, sigma_hat^2 / n_k)",
      mean(g[, 1]), sd(g[, 1]), mean(g[, 2]), sd(g[, 2]), mean(g[, 3]), mean(g[, 1] < g[, 2]))) }
# 图 8.8 只画了 200 次：从极大似然值出发、按原书抽法，200 次内出现标号互换（mu1 < mu2）的链占多少
sw <- replicate(200, { g <- gibbs(200, "原书"); c(any(g[, 1] < g[, 2]), sd(g[, 1]), sd(g[, 2])) })
cat(sprintf("    按原书抽法跑 200 条 200 次的链：出现标号互换的占 %.0f%%；没互换的链里 mu1、mu2 的平均标准差 %.2f、%.2f\n",
            100 * mean(sw[1, ]), mean(sw[2, sw[1, ] == 0]), mean(sw[3, sw[1, ] == 0])))
write.csv(rbind(data.frame(version = "book", iter = 1:5000, g1), data.frame(version = "flat", iter = 1:5000, g2)),
          "code/data/S11_gibbs.csv", row.names = FALSE)

# (5) 核对：方差和 pi 固定，(mu1, mu2) 取 [-2, 8]^2 上的均匀先验，后验正比于似然，在网格上直接算
#     （整个平面上的平坦先验会使后验不可积：一个均值跑到无穷远时，似然趋于“全部观测属于另一成分”的正常数）
g <- seq(-2, 8, length.out = 501)
LL <- outer(g, g, Vectorize(function(a, b) { t2 <- th; t2["mu1"] <- a; t2["mu2"] <- b; loglik(t2) }))
Pg <- exp(LL - max(LL)); Pg <- Pg / sum(Pg)
up <- outer(g, g, ">")                                       # mu1 > mu2：与原书标号一致的那个峰
Pm <- Pg * up; Pm <- Pm / sum(Pm)
m1 <- rowSums(Pm); m2 <- colSums(Pm)
sdg <- function(w) sqrt(sum(w * g^2) - sum(w * g)^2)
cat(sprintf("\n(5) 网格上的后验（[-2, 8]^2 上均匀先验，方差和 pi 固定）：标号互换的那个峰（mu1 < mu2）占后验质量的 %.0f%%，峰顶对数似然 %.2f（主峰 %.2f）\n",
            100 * sum(Pg[!up]), max(LL[!up]), max(LL)))
cat(sprintf("    只看主峰：mu1 后验均值 %.2f、标准差 %.2f；mu2 后验均值 %.2f、标准差 %.2f（与 (4) 中按条件后验抽的结果对照）\n",
            sum(m1 * g), sdg(m1), sum(m2 * g), sdg(m2)))
