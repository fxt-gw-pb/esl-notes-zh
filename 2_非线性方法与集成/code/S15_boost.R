# S15：第 10 章后半的 R 复现。运行：在卷二目录下 Rscript code/S15_boost.R（单核约 10 分钟），输出写到 code/S15_boost.out。
# 1. 图 10.9：式 (10.2) 的模拟（10 个独立标准正态特征，Y = 1 当且仅当 sum X_j^2 > chi^2_10(0.5)；训练 2000、测试 10000），
#    gbm 的二项偏差损失（算法 10.3），树的终端结点数 J = 2、10、50（interaction.depth = J - 1；gbm 不允许深度 50 以上，原书的 100 结点树做不了），不收缩、不抽样，400 棵树。
#    原书没有给出收缩参数等细节，这里只看三种树的大小谁好、大致差多少。
# 2. 10.14.3 节人口统计数据：ElemStatLearn 的 marketing（8993 人；原书 9243 份问卷），以职业（9 类）为结局、其余 13 个变量为预测变量，
#    随机 80% 训练、20% 测试，J = 6（interaction.depth = 5），nu = 0.1，树的棵数用训练集上 5 折交叉验证选。
suppressMessages(library(gbm))
dir.create("code/data", showWarnings = FALSE)

# ---------- 1. 图 10.9 ----------
set.seed(1009)
gen <- function(n) { X <- matrix(rnorm(n * 10), n, 10); d <- data.frame(X); d$y <- as.integer(rowSums(X^2) > qchisq(0.5, 10)); d }
tr <- gen(2000); te <- gen(10000)
res <- data.frame()
for (J in c(2, 10, 50)) {
  set.seed(J)
  f <- gbm(y ~ ., data = tr, distribution = "bernoulli", n.trees = 400, interaction.depth = J - 1,
           shrinkage = 1, bag.fraction = 1, n.minobsinnode = 5, verbose = FALSE)
  P <- predict(f, te, n.trees = c(50, 100, 200, 400), type = "link")
  res <- rbind(res, data.frame(J = J, t(colMeans((P > 0) != te$y))))
}
names(res) <- c("J", "M50", "M100", "M200", "M400")
cat("1. 图 10.9：测试误分类率（终端结点数 J，boosting 轮数 M）\n"); print(round(res, 3), row.names = FALSE)

# ---------- 2. 人口统计数据 ----------
load("../common/data/ElemStatLearn/marketing.RData")
d <- marketing[!is.na(marketing$Occupation), ]
d$Occupation <- factor(d$Occupation)
for (v in setdiff(names(d), c("Occupation", "Income", "Age", "Edu", "Lived", "Household", "Householdu18")))
  d[[v]] <- factor(d[[v]])                                  # 无序分类变量；有序的几个按数值处理
cat(sprintf("\n2. 人口统计数据：N = %d（职业非缺失），职业 %d 类，最多的一类占 %.1f%%\n",
            nrow(d), nlevels(d$Occupation), 100 * max(table(d$Occupation)) / nrow(d)))
set.seed(1043)
itr <- sample(nrow(d), round(0.8 * nrow(d))); dtr <- d[itr, ]; dte <- d[-itr, ]
f <- suppressWarnings(gbm(Occupation ~ ., data = dtr, distribution = "multinomial", n.trees = 1500, interaction.depth = 5,
                          shrinkage = 0.1, bag.fraction = 0.5, cv.folds = 5, n.cores = 1, verbose = FALSE))
M <- gbm.perf(f, method = "cv", plot.it = FALSE)
pr <- predict(f, dte, n.trees = M, type = "response")[, , 1]
cls <- levels(d$Occupation)[max.col(pr)]
err <- mean(cls != dte$Occupation)
cat(sprintf("交叉验证选的棵数 M = %d；测试误分类率 %.3f（原书 0.425）；零模型（都猜最多的一类）%.3f（原书 0.69）\n",
            M, err, mean(dte$Occupation != names(which.max(table(dtr$Occupation))))))
byc <- tapply(cls != dte$Occupation, dte$Occupation, mean)
cat("各类的测试误分类率（职业编码 1–9，见 ElemStatLearn::marketing 的说明）：\n"); print(round(byc, 3))
ri <- summary(f, n.trees = M, plotit = FALSE)
cat("相对重要性（最大者 = 100）：\n"); print(data.frame(var = ri$var, rel = round(100 * ri$rel.inf / max(ri$rel.inf), 1)), row.names = FALSE)
