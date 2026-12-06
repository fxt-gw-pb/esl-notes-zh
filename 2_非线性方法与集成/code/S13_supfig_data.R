# S13 补充图数据（第 15 章），供 code/supfig_S13.py 使用。运行：在卷二目录下 Rscript code/S13_supfig_data.R（单核约 5 分钟），输出写到 code/S13_supfig_data.out。
# 1. 两层抽样（15.4.1 节）：原书式 (15.8) 的模拟，Y = sum(X_j)/sqrt(50) + eps，N = 100，p = 50。
#    固定一个测试点 x0，在 12 个训练集上各长一片森林，记下每片森林前 30 棵树在 x0 的预测和整片森林的预测（m = 50 与 m = 5）；
#    另用 200 个训练集 × 200 棵树估计 x0 处的“训练集之间”与“训练集之内”的方差，并在 100 个测试点上平均 rho(x)。
# 2. 变量重要性（15.3.2 节）：SAheart 的 9 个预测变量，外加两个与 chd 无关的噪声变量（连续的标准正态、二值的 Bernoulli(0.5)），
#    重复 30 次（每次重抽噪声、换种子），记 Gini 重要性与袋外置换重要性，各自按最大值缩放到 100（同图 15.5）。
#    另做一次“共线性”对照：加一个 age 的近似副本（与 age 相关约 0.95），看 age 的置换重要性与删去 age 后的袋外误差。
# 3. 最小结点大小（15.3.4 节）：混合数据（mixture.example）上的分类随机森林，nodesize 从 1 到 50，每个取值 20 个种子；
#    在网格上用真实条件概率算测试误分类率与“预测概率与真实概率的均方差”（都按边际密度加权）。
# 4. 自适应近邻（15.4.3 节）：混合数据上的随机森林（同图 15.11，m = 1、nodesize = 1，2000 棵树），
#    算出森林在几个目标点 x0 上分给各训练点的权重：w_i(x0) = 每棵树里与 x0 同叶的自助样本中 i 所占的份额，再对树平均。
suppressMessages(library(randomForest)); suppressMessages(library(class))
load("../common/data/ElemStatLearn/SAheart.RData")
load("../common/data/ElemStatLearn/mixture.example.RData")
dir.create("code/data", showWarnings = FALSE)

# ---------- 1. 两层抽样 ----------
p <- 50; N <- 100
gen <- function(n) { X <- matrix(rnorm(n * p), n, p); list(X = X, y = rowSums(X) / sqrt(p) + rnorm(n)) }
set.seed(15081)
x0 <- matrix(rnorm(p), 1, p); mu0 <- sum(x0) / sqrt(p)
Xte <- matrix(rnorm(100 * p), 100, p)
show <- data.frame(); stats <- data.frame()
for (m in c(50, 5)) {
  for (k in 1:12) {
    d <- gen(N); f <- randomForest(d$X, d$y, ntree = 500, mtry = m)
    pr <- predict(f, x0, predict.all = TRUE)
    show <- rbind(show, data.frame(m = m, set = k, tree = 1:30, pred = pr$individual[1, 1:30], forest = pr$aggregate[1]))
  }
  B <- 200; fm <- wv <- numeric(200); fmT <- wvT <- matrix(NA, 200, 100)
  for (r in 1:200) {
    d <- gen(N); f <- randomForest(d$X, d$y, ntree = B, mtry = m)
    pr <- predict(f, rbind(x0, Xte), predict.all = TRUE)$individual
    fm[r] <- mean(pr[1, ]); wv[r] <- var(pr[1, ])
    fmT[r, ] <- rowMeans(pr[-1, ]); wvT[r, ] <- apply(pr[-1, ], 1, var)
  }
  within <- mean(wv); between <- var(fm) - within / B          # 有限 B 的森林均值还含 within/B，减去
  wT <- colMeans(wvT); bT <- apply(fmT, 2, var) - wT / B
  stats <- rbind(stats, data.frame(m = m, mu0 = mu0, within = within, between = between, total = within + between,
                                   rho = between / (between + within), rho_avg = mean(bT / (bT + wT)), mean_forest = mean(fm)))
}
write.csv(show, "code/data/S13_twolevel_show.csv", row.names = FALSE)
write.csv(stats, "code/data/S13_twolevel_stats.csv", row.names = FALSE)
cat("1. 两层抽样（x0 处的真值 mu0 = ", round(mu0, 3), "）\n", sep = ""); print(format(stats, digits = 3), row.names = FALSE)

# ---------- 2. 变量重要性 ----------
y <- factor(SAheart$chd); X0 <- SAheart[, names(SAheart) != "chd"]
imp <- data.frame()
for (r in 1:30) {
  set.seed(1500 + r)
  X <- X0; X$noise_cont <- rnorm(nrow(X)); X$noise_bin <- factor(rbinom(nrow(X), 1, 0.5))
  f <- randomForest(X, y, ntree = 1000, importance = TRUE)
  g <- f$importance[, "MeanDecreaseGini"]; a <- importance(f, type = 1, scale = FALSE)[, 1]
  imp <- rbind(imp, data.frame(rep = r, var = names(g), gini = 100 * g / max(g), perm = 100 * a / max(a)))
}
write.csv(imp, "code/data/S13_importance.csv", row.names = FALSE)
s <- aggregate(cbind(gini, perm) ~ var, imp, mean); s <- s[order(-s$gini), ]
cat("\n2. SAheart 变量重要性（30 次平均，各按最大值缩放到 100）\n"); print(format(s, digits = 3), row.names = FALSE)
cat(sprintf("连续噪声的 Gini 重要性高于 famhist 的比例：%.2f；置换重要性高于 famhist 的比例：%.2f\n",
            mean(imp$gini[imp$var == "noise_cont"] > imp$gini[imp$var == "famhist"]),
            mean(imp$perm[imp$var == "noise_cont"] > imp$perm[imp$var == "famhist"])))
# 共线性对照
co <- data.frame()
for (r in 1:20) {
  set.seed(1600 + r)
  Xc <- X0; Xc$age2 <- Xc$age + rnorm(nrow(Xc), 0, 0.33 * sd(Xc$age))
  f1 <- randomForest(X0, y, ntree = 1000, importance = TRUE)
  f2 <- randomForest(Xc, y, ntree = 1000, importance = TRUE)
  f3 <- randomForest(Xc[, names(Xc) != "age"], y, ntree = 1000)
  f4 <- randomForest(X0[, names(X0) != "age"], y, ntree = 1000)
  a1 <- importance(f1, type = 1, scale = FALSE)[, 1]; a2 <- importance(f2, type = 1, scale = FALSE)[, 1]
  co <- rbind(co, data.frame(rep = r, r_age = cor(Xc$age, Xc$age2), age_alone = a1["age"], age_withcopy = a2["age"], copy = a2["age2"],
                             oob_full = f1$err.rate[1000, 1], oob_drop_age = f4$err.rate[1000, 1],
                             oob_copy_full = f2$err.rate[1000, 1], oob_copy_drop_age = f3$err.rate[1000, 1]))
}
cat("共线性对照（20 次平均）：\n"); print(round(colMeans(co[, -1]), 4))

# ---------- 3. 最小结点大小 ----------
me <- mixture.example; w <- me$marginal / sum(me$marginal); p1 <- me$prob
Xm <- data.frame(x1 = me$x[, 1], x2 = me$x[, 2]); G <- data.frame(x1 = me$xnew[, 1], x2 = me$xnew[, 2]); ym <- factor(me$y)
ns <- c(1, 2, 3, 5, 8, 12, 20, 30, 50); nsr <- data.frame(); calib <- list()
for (n in ns) for (s in 1:20) {
  set.seed(2000 + 100 * n + s)
  f <- randomForest(Xm, ym, ntree = 500, nodesize = n)
  ph <- predict(f, G, type = "prob")[, 2]
  nsr <- rbind(nsr, data.frame(nodesize = n, seed = s, err = sum(w * ifelse(ph > 0.5, 1 - p1, p1)),
                               pmse = sum(w * (ph - p1)^2), train_err = mean(predict(f, Xm) != ym)))
  if (s == 1 && n %in% c(1, 20)) calib[[as.character(n)]] <- data.frame(nodesize = n, phat = ph, ptrue = p1, w = w)
}
write.csv(nsr, "code/data/S13_nodesize.csv", row.names = FALSE)
write.csv(do.call(rbind, calib), "code/data/S13_nodesize_calib.csv", row.names = FALSE)
cat("\n3. 混合数据：nodesize 与测试误差、概率均方差（20 个种子平均）\n")
print(round(aggregate(cbind(err, pmse, train_err) ~ nodesize, nsr, mean), 4), row.names = FALSE)

# ---------- 4. 自适应近邻 ----------
set.seed(1543)
f <- randomForest(Xm, ym, ntree = 2000, keep.inbag = TRUE)
tx <- data.frame(x1 = c(0.5, 1.6, -1.0), x2 = c(1.2, 0.3, 1.6))
nd_tr <- attr(predict(f, Xm, nodes = TRUE), "nodes"); nd_x <- attr(predict(f, tx, nodes = TRUE), "nodes")
inb <- f$inbag
W <- sapply(1:nrow(tx), function(j) {
  same <- sweep(nd_tr, 2, nd_x[j, ], "==") * inb               # 与 x0 同叶、且在该树自助样本中的次数
  rowMeans(sweep(same, 2, pmax(colSums(same), 1), "/"))
})
knn_idx <- sapply(1:nrow(tx), function(j) order(sqrt((Xm$x1 - tx$x1[j])^2 + (Xm$x2 - tx$x2[j])^2))[1:3])
out <- data.frame(Xm, y = me$y, W); names(out)[4:6] <- paste0("w", 1:3)
for (j in 1:3) out[[paste0("knn", j)]] <- as.integer(seq_len(nrow(Xm)) %in% knn_idx[, j])
write.csv(out, "code/data/S13_adaptnn.csv", row.names = FALSE)
write.csv(tx, "code/data/S13_adaptnn_targets.csv", row.names = FALSE)
cat("\n4. 自适应近邻：各目标点的权重和、有效近邻数 1/sum(w^2)、权重最大的 5 个点所占份额\n")
for (j in 1:3) cat(sprintf("  x0 = (%.1f, %.1f)：和 %.3f，有效近邻数 %.1f，前 5 个点 %.2f，权重 > 0 的点 %d 个\n",
                           tx$x1[j], tx$x2[j], sum(W[, j]), 1 / sum(W[, j]^2), sum(sort(W[, j], decreasing = TRUE)[1:5]), sum(W[, j] > 0)))
