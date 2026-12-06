# S11：复现 ESL 8.7.1 节 bagging 的模拟（图 8.10）。
# 设定同原书：N = 30，p = 5 个标准正态特征、两两相关 0.95；Pr(Y = 1 | x1 <= 0.5) = 0.2，Pr(Y = 1 | x1 > 0.5) = 0.8，
#   贝叶斯错误率 0.2；测试集 2000 例；分类树不剪枝，B = 200 个自助样本；“投票”（consensus）与“平均概率”（probability）两种合成。
# 树的停止规则：原书用 S-PLUS 的 tree()，默认节点至少 10 个观测才分、子节点至少 5 个；这里用 rpart 取同样的规则、cp = 0（不剪枝）。
# 原书只画了一个训练集；这里重复 50 个训练集取平均。运行：Rscript code/S11_bagging.R（约 1 分钟）。
suppressMessages(library(rpart))
set.seed(871)
N <- 30; P <- 5; NTE <- 2000; B <- 200; R <- 50
L <- chol(matrix(0.95, P, P) + diag(0.05, P))
gen <- function(n) { X <- matrix(rnorm(n * P), n, P) %*% L
  y <- rbinom(n, 1, ifelse(X[, 1] <= 0.5, 0.2, 0.8))
  d <- data.frame(X); d$y <- factor(y, levels = 0:1); d }
ctl <- rpart.control(minsplit = 10, minbucket = 5, cp = 0, xval = 0)
# 拟合一棵树，返回 list(p = 测试集上 P(Y = 1) 的预测, root = 根节点切分变量号)；自助样本只含一类时，树就是常数
fit_tree <- function(d, te) {
  if (length(unique(d$y)) == 1) return(list(p = rep(as.numeric(as.character(d$y[1])), nrow(te)), root = NA))
  f <- rpart(y ~ ., d, method = "class", control = ctl)
  list(p = predict(f, te)[, 2],
       root = if (nrow(f$frame) > 1) match(as.character(f$frame$var[1]), paste0("X", 1:P)) else NA)
}
one <- function() {
  tr <- gen(N); te <- gen(NTE); yte <- te$y == "1"
  e0 <- mean((fit_tree(tr, te)$p > 0.5) != yte)
  vote <- prob <- numeric(NTE); ev <- ep <- numeric(B); vars <- integer(B)
  for (b in 1:B) {
    fb <- fit_tree(tr[sample(N, replace = TRUE), ], te); pb <- fb$p
    vote <- vote + (pb > 0.5); prob <- prob + pb
    ev[b] <- mean((vote / b > 0.5) != yte); ep[b] <- mean((prob / b > 0.5) != yte)
    vars[b] <- fb$root
  }
  list(e0 = e0, ev = ev, ep = ep, root_x1 = mean(vars == 1, na.rm = TRUE))
}
res <- replicate(R, one(), simplify = FALSE)
e0 <- sapply(res, `[[`, "e0"); ev <- sapply(res, `[[`, "ev"); ep <- sapply(res, `[[`, "ep")
cat(sprintf("图 8.10（%d 个训练集的平均）：单棵树测试错误率 %.3f；bagging 200 棵：投票 %.3f，平均概率 %.3f；贝叶斯 0.200\n",
            R, mean(e0), mean(ev[B, ]), mean(ep[B, ])))
cat("    原书（一个训练集）：单棵树约 0.45，bagging 约 0.36–0.37\n")
cat(sprintf("    bagging 比单棵树错误率低的训练集占 %.0f%%；B = 1/10/50/200 时投票的平均错误率 %s\n",
            100 * mean(ev[B, ] < e0), paste(sprintf("%.3f", rowMeans(ev)[c(1, 10, 50, 200)]), collapse = " / ")))
hard <- e0 >= 0.4
cat(sprintf("    单棵树错误率的 10%%/50%%/90%% 分位数 %s；像原书那样单棵树 >= 0.40 的训练集有 %d 个，其中 bagging（投票）平均 %.3f\n",
            paste(sprintf("%.3f", quantile(e0, c(0.1, 0.5, 0.9))), collapse = " / "), sum(hard), mean(ev[B, hard])))
cat(sprintf("    自助树根节点用 x1 切分的比例平均 %.2f（其余用与 x1 高度相关的 x2–x5）\n", mean(sapply(res, `[[`, "root_x1"))))
dir.create("code/data", showWarnings = FALSE)
write.csv(data.frame(B = 1:B, vote = rowMeans(ev), prob = rowMeans(ep), single = mean(e0)),
          "code/data/S11_bagging_curve.csv", row.names = FALSE)
