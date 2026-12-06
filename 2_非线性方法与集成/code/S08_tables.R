# S08：复现 ESL 表 5.1（南非心脏病数据，自然样条 logistic 回归，按 AIC 逐步删除后的最终模型）
# 设定（5.2.2 节）：除二值的 famhist 外，每个连续预测变量用 4 个自然样条基函数（ns(x, df = 4)，
#   内部结点取分位数）；从 sbp、tobacco、ldl、famhist、obesity、alcohol、age 出发（与 4.4.2 节相同，不含 adiposity、typea），
#   按 AIC 逐组删除；最后对留下的每一项做似然比检验（drop1）。
# 数据：common/data/ElemStatLearn/SAheart.RData。运行：Rscript code/S08_tables.R（几秒）。
suppressMessages(library(splines))
load("../common/data/ElemStatLearn/SAheart.RData")
d <- SAheart
full <- glm(chd ~ ns(sbp, 4) + ns(tobacco, 4) + ns(ldl, 4) + famhist + ns(obesity, 4) +
              ns(alcohol, 4) + ns(age, 4), family = binomial, data = d)
fit <- step(full, direction = "backward", trace = 0)
cat("逐步删除后留下的项：", attr(terms(fit), "term.labels"), "\n\n")
tab <- drop1(fit, test = "LRT")
tab[, "Deviance"] <- round(tab[, "Deviance"], 2); tab[, "AIC"] <- round(tab[, "AIC"], 2)
tab[, "LRT"] <- round(tab[, "LRT"], 3); tab[, "Pr(>Chi)"] <- round(tab[, "Pr(>Chi)"], 3)
print(tab)

# ---- 5.2.3 节：音素 aa 与 ao 的分类（原书第 149–150 页的训练、测试错误率） ----
# 256 个对数周期图值作预测变量。原始 logistic 回归 vs 系数限制为 beta(f) = H theta 的光滑形式
#   （H 为频率上的 12 个自然三次样条基，结点均匀分布；即对 x* = H^T x 做 logistic 回归）。
# 原书只说每个系数“实际只有约四个观测”（训练集约 1000 例），没有给出划分方法。这里先按 speaker 字段的
#   train / test 前缀划分算一次，再做 100 次随机 1000 / 717 划分取平均。
load("../common/data/ElemStatLearn/phoneme.RData")
ph <- droplevels(subset(phoneme, g %in% c("aa", "ao")))
X <- as.matrix(ph[, 1:256]); y <- as.numeric(ph$g == "ao")
tr <- grepl("^train", ph$speaker)
err <- function(f, Z) { p <- predict(f, newdata = data.frame(Z), type = "response"); c(mean((p[tr] > 0.5) != y[tr]), mean((p[!tr] > 0.5) != y[!tr])) }
raw <- suppressWarnings(glm(y ~ ., family = binomial, data = data.frame(y = y, X)[tr, ]))
H <- ns(1:256, df = 12)
Xs <- X %*% H; colnames(Xs) <- paste0("h", 1:12)
res <- glm(y ~ ., family = binomial, data = data.frame(y = y, Xs)[tr, ])
cat("\n音素 aa/ao：训练", sum(tr), "例、测试", sum(!tr), "例\n")
print(round(rbind(原始 = err(raw, X), 光滑限制 = err(res, Xs)), 3) |> `colnames<-`(c("训练错误率", "测试错误率")))

set.seed(1)
rs <- t(replicate(100, {
  tr <<- seq_along(y) %in% sample(length(y), 1000)
  raw <- suppressWarnings(glm(y ~ ., family = binomial, data = data.frame(y = y, X)[tr, ]))
  res <- glm(y ~ ., family = binomial, data = data.frame(y = y, Xs)[tr, ])
  c(err(raw, X), err(res, Xs))
}))
cat("\n100 次随机 1000 / 717 划分的平均错误率（括号内为标准差）：\n")
m <- colMeans(rs); s <- apply(rs, 2, sd)
out <- matrix(sprintf("%.3f (%.3f)", m, s), 2, byrow = TRUE, dimnames = list(c("原始", "光滑限制"), c("训练错误率", "测试错误率")))
print(noquote(out))
