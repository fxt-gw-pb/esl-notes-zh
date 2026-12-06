# S13b-isle（16.3.1 节）的数据。运行：在卷二目录下 taskpolicy -b Rscript code/S13b_isle.R > code/S13b_isle.out（单核约 5 分钟）。
# 输出 code/data/S13b_isle_*.csv，画图见 code/supfig_S13b.py。
#
# 设定同图 16.7：spam 数据随机划分（测试 1536 封，种子同 S13 的做法另取），按算法 16.2 生成 2500 棵树：gbm 二项偏差，
# 5 个终端结点（interaction.depth = 4），nu = 0.05，每棵树用一半样本（eta = 1/2，不放回）。
# 第 m 棵树对线性预测的贡献 T_m(x) = F_m(x) - F_{m-1}(x)（已含 nu，gbm 本身给每棵树的权重都是 1）。
# 后处理按式 (16.9)：对 2500 个 T_m 在训练集上的取值做 lasso（二项，cv.glmnet 10 折，不标准化，即惩罚 sum |alpha_m|）。
# 记录：gbm 前 m 棵树的测试误分类率；lasso 路径上每个 lambda 的非零树数和测试误分类率；lambda.min、lambda.1se 处每棵树的权重。
suppressMessages({library(gbm); library(glmnet)})
dir.create("code/data", showWarnings = FALSE)
load("../common/data/ElemStatLearn/spam.RData")
y <- as.integer(spam$spam == "spam"); X <- spam[, names(spam) != "spam"]
set.seed(1601); te <- sample(nrow(X), 1536)
Xtr <- X[-te, ]; Xte <- X[te, ]; ytr <- y[-te]; yte <- y[te]
M <- 2500
set.seed(1604)
f <- gbm.fit(Xtr, ytr, distribution = "bernoulli", n.trees = M, interaction.depth = 4, shrinkage = 0.05,
             bag.fraction = 0.5, n.minobsinnode = 10, verbose = FALSE)
Ftr <- predict(f, Xtr, n.trees = 1:M, type = "link"); Fte <- predict(f, Xte, n.trees = 1:M, type = "link")
Ttr <- Ftr - cbind(f$initF, Ftr[, -M]); Tte <- Fte - cbind(f$initF, Fte[, -M])
gb_err <- colMeans((Fte > 0) != yte)
set.seed(1605)
cv <- cv.glmnet(Ttr, ytr, family = "binomial", alpha = 1, nfolds = 10, standardize = FALSE)
P <- predict(cv$glmnet.fit, Tte, type = "link")
path <- data.frame(lambda = cv$lambda, nz = cv$nzero, cvdev = cv$cvm, test_err = colMeans((P > 0) != yte))
w_min <- as.vector(coef(cv, s = "lambda.min"))[-1]; w_1se <- as.vector(coef(cv, s = "lambda.1se"))[-1]
write.csv(data.frame(m = 1:M, gbm_err = gb_err), "code/data/S13b_isle_gbm.csv", row.names = FALSE)
write.csv(path, "code/data/S13b_isle_path.csv", row.names = FALSE)
write.csv(data.frame(m = 1:M, w_min = w_min, w_1se = w_1se), "code/data/S13b_isle_w.csv", row.names = FALSE)
i_min <- which(cv$lambda == cv$lambda.min); i_1se <- which(cv$lambda == cv$lambda.1se)
cat(sprintf("ISLE（spam，训练 %d、测试 %d；测试集上 1 封邮件 = %.4f）\n", length(ytr), length(yte), 1 / length(yte)))
cat(sprintf("gbm：200 棵 %.4f，500 棵 %.4f，1000 棵 %.4f，2500 棵 %.4f；最低 %.4f（第 %d 棵）\n",
            gb_err[200], gb_err[500], gb_err[1000], gb_err[M], min(gb_err), which.min(gb_err)))
cat(sprintf("lasso 后处理：lambda.min 保留 %d 棵，测试误差 %.4f；lambda.1se 保留 %d 棵，测试误差 %.4f；路径上最低 %.4f（%d 棵）\n",
            path$nz[i_min], path$test_err[i_min], path$nz[i_1se], path$test_err[i_1se], min(path$test_err), path$nz[which.min(path$test_err)]))
for (k in c(25, 50, 100, 200, 400)) { j <- which.min(abs(path$nz - k)); cat(sprintf("  路径上约 %d 棵（%d）：测试误差 %.4f\n", k, path$nz[j], path$test_err[j])) }
for (nm in c("min", "1se")) {
  w <- if (nm == "min") w_min else w_1se
  cat(sprintf("lambda.%s 的权重：非零 %d，负的 %d；正权重中位数 %.2f、最大 %.2f；权重之和 %.1f（gbm 为 %d）\n",
              nm, sum(w != 0), sum(w < 0), median(w[w > 0]), max(w), sum(w), M))
  cat(sprintf("  非零的分布：第 1-100 棵 %d，101-500 棵 %d，501-1000 棵 %d，1001-2500 棵 %d\n",
              sum(w[1:100] != 0), sum(w[101:500] != 0), sum(w[501:1000] != 0), sum(w[1001:M] != 0)))
}
