# S15 补充图的数据（R 的 gbm 2.3.1）。运行：在卷二目录下 taskpolicy -b Rscript code/S15_supfig_data.R > code/S15_supfig_data.out（单核约 10 分钟）。
# 输出 code/data/S15_*.csv，画图见 code/supfig_S15.py。gbm 的 interaction.depth = d 时每棵树有 d 次切分、d + 1 个终端结点，即 J = d + 1。
#
# 1. S15-interact（10.11 节）：真实模型的交互作用阶数与树的规模 J。10 个独立标准正态特征，logit P(Y=1|X) = eta(X)：
#      A 纯加性    eta = 0.5 * sum_{j=1..6} (X_j^2 - 1)
#      B 二阶交互  eta = 1.2 * (X1 X2 + X3 X4 + X5 X6)
#      C 主效应加三阶交互  eta = 0.6 * (X1 + X2 + X3) + X1 X2 X3
#      D 纯三阶交互（没有任何低阶成分，不画进图，只在正文里提）  eta = 0.8 * (X1 X2 X3 + X4 X5 X6)
#    训练 2000、验证 5000（选 M）、测试 10000；二项偏差，nu = 0.1，不抽样，M <= 2000；J = 2, 3, 4, 6, 10, 20；3 个种子。
#    指标：测试集上的平均偏差减去真实模型的平均偏差（超额偏差，0 为最好）。对照：mgcv 的加性 logistic GAM（10 个 s(X_j)）。
# 2. S15-shrink（10.12 节）：南非心脏病数据（N = 462，chd 为结局，9 个预测变量），树桩（J = 2），不抽样，
#    nu = 1、0.1、0.01，10 次重复的 5 折交叉验证，记录 M = 1..5000 时验证集的平均二项偏差和 AUC。
# 3. S15-rcs（10.14.1 节末）：同一数据，树桩 boosting（nu = 0.01）是加性模型，age、tobacco 的偏依赖就是该变量所有树桩之和。
#    画 M = 10、100、M*（上面 nu = 0.01 时交叉验证偏差最小的 M）三个阶段，与 logistic 回归（age、tobacco 用 4 结点限制性立方样条，
#    结点取 5%、35%、65%、95% 分位数，其余 7 个变量线性）对照。两者都画对数比值尺度，各自减去在样本上的平均值。
suppressMessages({library(gbm); library(mgcv); library(splines)})
dir.create("code/data", showWarnings = FALSE)
dev <- function(y, eta) mean(-2 * (y * eta - log1p(exp(eta))))      # 平均二项偏差（每个观测）
auc <- function(y, s) { r <- rank(s); n1 <- sum(y); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }

# ---------------- 1. 交互作用阶数 × 树的规模 ----------------
etaf <- list(A = function(X) 0.5 * rowSums(X[, 1:6]^2 - 1),
             B = function(X) 1.2 * (X[, 1] * X[, 2] + X[, 3] * X[, 4] + X[, 5] * X[, 6]),
             C = function(X) 0.6 * (X[, 1] + X[, 2] + X[, 3]) + X[, 1] * X[, 2] * X[, 3],
             D = function(X) 0.8 * (X[, 1] * X[, 2] * X[, 3] + X[, 4] * X[, 5] * X[, 6]))
gen <- function(n, sc) { X <- matrix(rnorm(n * 10), n, 10); e <- etaf[[sc]](X); d <- data.frame(X); d$y <- rbinom(n, 1, plogis(e)); list(d = d, eta = e) }
Js <- c(2, 3, 4, 6, 10, 20); out <- data.frame()
for (sc in names(etaf)) for (seed in 1:3) {
  set.seed(100 * seed + match(sc, names(etaf)))
  tr <- gen(2000, sc); va <- gen(5000, sc); te <- gen(10000, sc)
  bayes <- dev(te$d$y, te$eta)
  for (J in Js) {
    f <- gbm(y ~ ., data = tr$d, distribution = "bernoulli", n.trees = 2000, interaction.depth = J - 1,
             shrinkage = 0.1, bag.fraction = 1, n.minobsinnode = 10, verbose = FALSE)
    grid <- seq(10, 2000, by = 10)
    vd <- apply(predict(f, va$d, n.trees = grid, type = "link"), 2, function(e) dev(va$d$y, e))
    M <- grid[which.min(vd)]
    out <- rbind(out, data.frame(scen = sc, seed = seed, J = as.character(J), M = M,
                                 excess = dev(te$d$y, predict(f, te$d, n.trees = M, type = "link")) - bayes))
  }
  g <- gam(y ~ s(X1) + s(X2) + s(X3) + s(X4) + s(X5) + s(X6) + s(X7) + s(X8) + s(X9) + s(X10), family = binomial, data = tr$d)
  out <- rbind(out, data.frame(scen = sc, seed = seed, J = "GAM", M = NA,
                               excess = dev(te$d$y, predict(g, te$d, type = "link")) - bayes))
  cat(sprintf("场景 %s 种子 %d 完成\n", sc, seed))
}
write.csv(out, "code/data/S15_interact.csv", row.names = FALSE)
s1 <- aggregate(cbind(excess, M) ~ scen + J, out, mean, na.action = na.pass)
cat("\n1. 超额测试偏差（3 个种子平均）与验证集选的 M：\n"); print(s1[order(s1$scen, suppressWarnings(as.numeric(s1$J))), ], row.names = FALSE, digits = 3)

# ---------------- 2. 收缩与迭代次数（SAheart） ----------------
load("../common/data/ElemStatLearn/SAheart.RData")
sa <- SAheart; sa$famhist <- as.integer(sa$famhist == "Present")
nus <- c(1, 0.1, 0.01); Mmax <- 5000
grid <- unique(round(exp(seq(log(1), log(Mmax), length.out = 120))))
res <- data.frame()
for (rep in 1:10) {
  set.seed(2000 + rep); fold <- sample(rep(1:5, length.out = nrow(sa)))
  for (k in 1:5) {
    tr <- sa[fold != k, ]; va <- sa[fold == k, ]
    for (nu in nus) {
      f <- gbm(chd ~ ., data = tr, distribution = "bernoulli", n.trees = Mmax, interaction.depth = 1,
               shrinkage = nu, bag.fraction = 1, n.minobsinnode = 10, verbose = FALSE)
      P <- predict(f, va, n.trees = grid, type = "link")
      res <- rbind(res, data.frame(rep = rep, fold = k, nu = nu, M = grid,
                                   dev = apply(P, 2, function(e) dev(va$chd, e)) * nrow(va),
                                   auc = apply(P, 2, function(e) auc(va$chd, e)), n = nrow(va)))
    }
  }
}
cv <- aggregate(cbind(dev, n) ~ rep + nu + M, res, sum); cv$dev <- cv$dev / cv$n     # 每次重复：5 折合起来的平均偏差
ca <- aggregate(auc ~ rep + nu + M, res, mean)
cvm <- merge(aggregate(dev ~ nu + M, cv, mean), aggregate(auc ~ nu + M, ca, mean))
cvm$dev_sd <- aggregate(dev ~ nu + M, cv, sd)$dev[match(paste(cvm$nu, cvm$M), with(aggregate(dev ~ nu + M, cv, sd), paste(nu, M)))]
write.csv(cvm, "code/data/S15_shrink.csv", row.names = FALSE)
null_dev <- dev(sa$chd, rep(qlogis(mean(sa$chd)), nrow(sa)))
cat(sprintf("\n2. SAheart：零模型平均偏差 %.3f\n", null_dev))
for (nu in nus) {
  d <- cvm[cvm$nu == nu, ]; d <- d[order(d$M), ]; i <- which.min(d$dev); j <- which.max(d$auc)
  cat(sprintf("nu = %-5g 偏差最小 M* = %4d（%.3f）；AUC 最大 M = %4d（%.3f）；M = %d 时偏差 %.3f、AUC %.3f\n",
              nu, d$M[i], d$dev[i], d$M[j], d$auc[j], max(d$M), d$dev[nrow(d)], d$auc[nrow(d)]))
}
Mstar <- cvm$M[cvm$nu == 0.01][which.min(cvm$dev[cvm$nu == 0.01])]

# ---------------- 3. 树桩的偏依赖 vs 限制性立方样条 ----------------
set.seed(3)
f <- gbm(chd ~ ., data = sa, distribution = "bernoulli", n.trees = max(Mstar, 100), interaction.depth = 1,
         shrinkage = 0.01, bag.fraction = 1, n.minobsinnode = 10, verbose = FALSE)
rcsb <- function(x) { q <- quantile(x, c(0.05, 0.35, 0.65, 0.95)); ns(x, knots = q[2:3], Boundary.knots = q[c(1, 4)]) }
pd <- data.frame()
for (v in c("age", "tobacco")) {
  xg <- seq(min(sa[[v]]), max(sa[[v]]), length.out = 200)
  for (M in c(10, 100, Mstar)) {
    p <- plot(f, i.var = v, n.trees = M, continuous.resolution = 200, return.grid = TRUE)   # 偏依赖（式 10.48），对数比值尺度
    y <- approx(p[[v]], p$y, xout = xg, method = "constant", rule = 2, f = 0)$y
    yc <- y - mean(approx(p[[v]], p$y, xout = sa[[v]], method = "constant", rule = 2, f = 0)$y)
    pd <- rbind(pd, data.frame(var = v, model = paste0("M", M), x = xg, y = yc))
  }
}
B_age <- rcsb(sa$age); B_tob <- rcsb(sa$tobacco)
lg <- glm(chd ~ B_age + B_tob + sbp + ldl + adiposity + famhist + typea + obesity + alcohol, family = binomial, data = sa)
for (v in c("age", "tobacco")) {
  B <- if (v == "age") B_age else B_tob
  cf <- coef(lg)[grep(if (v == "age") "B_age" else "B_tob", names(coef(lg)))]
  xg <- seq(min(sa[[v]]), max(sa[[v]]), length.out = 200)
  y <- as.vector(predict(B, xg) %*% cf); y0 <- mean(as.vector(B %*% cf))
  pd <- rbind(pd, data.frame(var = v, model = "RCS", x = xg, y = y - y0))
}
write.csv(pd, "code/data/S15_rcs.csv", row.names = FALSE)
write.csv(data.frame(var = rep(c("age", "tobacco"), each = 4),
                     knot = c(quantile(sa$age, c(.05, .35, .65, .95)), quantile(sa$tobacco, c(.05, .35, .65, .95)))),
          "code/data/S15_rcs_knots.csv", row.names = FALSE)
ri <- summary(f, n.trees = Mstar, plotit = FALSE)
cat(sprintf("\n3. 树桩 boosting（nu = 0.01，M* = %d）各变量被选作切分的树数：\n", Mstar))
vars <- sapply(1:Mstar, function(m) f$var.names[pretty.gbm.tree(f, m)$SplitVar[1] + 1]); print(table(vars))
cat("各变量的相对影响（最大者 = 100）：\n"); print(data.frame(var = ri$var, rel = round(100 * ri$rel.inf / max(ri$rel.inf), 1)), row.names = FALSE)
cat(sprintf("age 偏依赖（M*）的取值范围：%.2f 到 %.2f；tobacco：%.2f 到 %.2f\n",
            min(pd$y[pd$var == "age" & pd$model == paste0("M", Mstar)]), max(pd$y[pd$var == "age" & pd$model == paste0("M", Mstar)]),
            min(pd$y[pd$var == "tobacco" & pd$model == paste0("M", Mstar)]), max(pd$y[pd$var == "tobacco" & pd$model == paste0("M", Mstar)])))
cat(sprintf("tobacco 的 95%% 分位数 %.1f，最大值 %.1f\n", quantile(sa$tobacco, .95), max(sa$tobacco)))
