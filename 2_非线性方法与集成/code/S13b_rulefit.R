# S13b-rulefit（16.3.2 节）的数据。运行：在卷二目录下 taskpolicy -b Rscript code/S13b_rulefit.R > code/S13b_rulefit.out（单核约 25 分钟）。
# 输出 code/data/S13b_rulefit_*.csv，画图见 code/supfig_S13b.py。
#
# 南非心脏病数据（462 例，chd），R 包 pre（Fokkema 2020）的规则集成，默认设定：
# 500 棵深度不超过 3 的树（每棵用一半样本，学习率 0.01），树的每个结点都转成规则，加上缩尾后的线性项，lasso（10 折）选项。
# 记录 lambda.1se 处的非零项、系数和重要性（|系数| × 该项的标准差）。另做 5 次重复的 5 折交叉验证，比较
# 主效应 logistic 回归、规则集成（只用规则）、规则集成（规则 + 线性项）的平均偏差和 AUC（预测都取 lambda.1se）。
# （这一节原与 ISLE 写在同一脚本 S13b_supfig_data.R 里，两节各自 set.seed，结果与单独运行相同；ISLE 已移到 S13b_isle.R。）
suppressMessages({library(glmnet); library(pre)})
dir.create("code/data", showWarnings = FALSE)
dev <- function(y, p) { p <- pmin(pmax(p, 1e-6), 1 - 1e-6); mean(-2 * (y * log(p) + (1 - y) * log(1 - p))) }
auc <- function(y, s) { r <- rank(s); n1 <- sum(y); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }

# ---------------- 规则集成 ----------------
load("../common/data/ElemStatLearn/SAheart.RData")
sa <- SAheart; sa$chd <- factor(sa$chd)
set.seed(1603)
fit <- pre(chd ~ ., data = sa, family = "binomial")
cf <- coef(fit, penalty.par.val = "lambda.1se"); cf <- cf[cf$coefficient != 0, ]
imp <- importance(fit, penalty.par.val = "lambda.1se", plot = FALSE)$baseimps
tab <- merge(cf, imp[, c("rule", "imp")], by = "rule", all.x = TRUE)
tab <- tab[tab$rule != "(Intercept)", ]
write.csv(data.frame(rule = tab$rule, desc = tab$description, coef = tab$coefficient, imp = tab$imp),
          "code/data/S13b_rulefit_terms.csv", row.names = FALSE)
cat(sprintf("规则集成（SAheart）：候选规则 %d 条；lambda.1se 处非零项 %d 个（规则 %d、线性项 %d）\n",
            nrow(fit$rules), nrow(tab), sum(grepl("^rule", tab$rule)), sum(!grepl("^rule", tab$rule))))
print(tab[order(-tab$imp), c("rule", "description", "coefficient", "imp")], row.names = FALSE, digits = 3)

res <- data.frame()
for (rep in 1:5) {
  set.seed(1700 + rep); fold <- sample(rep(1:5, length.out = nrow(sa)))
  for (k in 1:5) {
    tr <- sa[fold != k, ]; va <- sa[fold == k, ]; yv <- as.integer(va$chd == "1")
    g <- glm(chd ~ ., family = binomial, data = tr); pg <- predict(g, va, type = "response")
    pb <- pre(chd ~ ., data = tr, family = "binomial"); pbp <- predict(pb, va, type = "response", penalty.par.val = "lambda.1se")
    pr <- pre(chd ~ ., data = tr, family = "binomial", type = "rules"); prp <- predict(pr, va, type = "response", penalty.par.val = "lambda.1se")
    for (m in list(list("logistic", pg), list("rules", prp), list("rules+linear", pbp)))
      res <- rbind(res, data.frame(rep = rep, fold = k, model = m[[1]], dev = dev(yv, m[[2]]) * length(yv), auc = auc(yv, m[[2]]), n = length(yv)))
  }
  cat(sprintf("重复 %d 完成\n", rep))
}
agg <- merge(aggregate(cbind(dev, n) ~ rep + model, res, sum), aggregate(auc ~ rep + model, res, mean))
agg$dev <- agg$dev / agg$n
write.csv(agg, "code/data/S13b_rulefit_cv.csv", row.names = FALSE)
cat("交叉验证（5 次重复的 5 折；平均偏差为每个观测的平均）：\n")
print(aggregate(cbind(dev, auc) ~ model, agg, function(v) sprintf("%.3f (SD %.3f)", mean(v), sd(v))), row.names = FALSE)
