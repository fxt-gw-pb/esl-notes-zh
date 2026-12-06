# S13：第 15 章的 R 复现。运行：在卷二目录下 Rscript code/S13_rf.R（单核约 10 分钟），输出写到 code/S13_rf.out。
# 1. 图 15.11：混合数据（mixture.example，200 个训练点）上的随机森林与 3 近邻。
#    测试误差不另抽测试集，而是用数据自带的网格：网格点上的真实条件概率 prob 与边际密度 marginal 都已知，
#    误差 = sum(marginal * Pr(判错)) / sum(marginal)，等于在无穷大测试集上的误差（网格近似）。
# 2. 图 15.1、15.4：spam 数据。原书的训练/测试划分（spam.traintest）本地没有，这里按同样大小随机划分（测试 1536 例），
#    共划 5 次：随机森林 m = floor(sqrt(57)) = 7 与 bagging（m = 57）各 1000 棵树；第 1 次划分另用 2500 棵树记下袋外误差与测试误差的曲线。
suppressMessages(library(randomForest)); suppressMessages(library(class))
load("../common/data/ElemStatLearn/mixture.example.RData")
load("../common/data/ElemStatLearn/spam.RData")
dir.create("code/data", showWarnings = FALSE)

# ---------- 1. 混合数据 ----------
me <- mixture.example
w <- me$marginal / sum(me$marginal); p1 <- me$prob
err_grid <- function(cls) sum(w * ifelse(cls == 1, 1 - p1, p1))
X <- data.frame(x1 = me$x[, 1], x2 = me$x[, 2]); G <- data.frame(x1 = me$xnew[, 1], x2 = me$xnew[, 2])
cat(sprintf("混合数据：贝叶斯错误率（网格）%.3f\n", sum(w * pmin(p1, 1 - p1))))
te <- tr <- numeric(5)
for (s in 1:5) {
  set.seed(s); f <- randomForest(X, factor(me$y), ntree = 500)   # p = 2，默认 m = 1、分类最小结点 1
  tr[s] <- mean(predict(f, X) != me$y); te[s] <- err_grid(as.numeric(as.character(predict(f, G))))
}
cat(sprintf("随机森林（500 棵，m = 1）：训练误差 %s；测试误差 %s（5 个种子）\n",
            paste(sprintf("%.3f", tr), collapse = " "), paste(sprintf("%.3f", te), collapse = " ")))
k3 <- as.numeric(as.character(knn(X, G, factor(me$y), k = 3)))
k3tr <- mean(as.numeric(as.character(knn(X, X, factor(me$y), k = 3))) != me$y)
cat(sprintf("3 近邻：训练误差 %.3f，测试误差 %.3f\n", k3tr, err_grid(k3)))

# ---------- 2. spam ----------
y <- spam$spam; Xs <- spam[, names(spam) != "spam"]
cat(sprintf("\nspam：N = %d，p = %d，垃圾邮件 %.1f%%\n", nrow(Xs), ncol(Xs), 100 * mean(y == "spam")))
res <- data.frame()
for (s in 1:5) {
  set.seed(100 + s); ite <- sample(nrow(Xs), 1536); itr <- setdiff(seq_len(nrow(Xs)), ite)
  nt <- if (s == 1) 2500 else 1000
  set.seed(200 + s)
  rf <- randomForest(Xs[itr, ], y[itr], xtest = Xs[ite, ], ytest = y[ite], ntree = nt, mtry = 7)
  set.seed(300 + s)
  bg <- randomForest(Xs[itr, ], y[itr], xtest = Xs[ite, ], ytest = y[ite], ntree = 1000, mtry = 57)
  res <- rbind(res, data.frame(split = s, rf_test = rf$test$err.rate[1000, 1], rf_oob = rf$err.rate[1000, 1],
                               bag_test = bg$test$err.rate[1000, 1], bag_oob = bg$err.rate[1000, 1]))
  if (s == 1) {
    write.csv(data.frame(trees = seq_len(nt), oob = rf$err.rate[, 1], test = rf$test$err.rate[, 1]),
              "code/data/S13_spam_oob.csv", row.names = FALSE)
    cat(sprintf("第 1 次划分，2500 棵：随机森林测试误差 %.4f，袋外误差 %.4f\n", rf$test$err.rate[nt, 1], rf$err.rate[nt, 1]))
    imp <- importance(randomForest(Xs[itr, ], y[itr], ntree = 1000, mtry = 7, importance = TRUE))
    o <- order(-imp[, "MeanDecreaseGini"])
    cat("Gini 重要性前 8：", paste(rownames(imp)[o[1:8]], collapse = ", "), "\n")
    o2 <- order(-imp[, "MeanDecreaseAccuracy"])
    cat("置换重要性前 8：", paste(rownames(imp)[o2[1:8]], collapse = ", "), "\n")
  }
}
cat("各次划分的误差（1000 棵树）：\n"); print(round(res, 4), row.names = FALSE)
cat(sprintf("5 次划分平均：随机森林测试 %.4f（%.4f–%.4f），bagging 测试 %.4f（%.4f–%.4f）\n",
            mean(res$rf_test), min(res$rf_test), max(res$rf_test), mean(res$bag_test), min(res$bag_test), max(res$bag_test)))
cat(sprintf("测试集 1536 例时，错误率 0.05 的二项标准误约 %.4f\n", sqrt(0.05 * 0.95 / 1536)))
