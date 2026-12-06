# S05：复现 ESL 第 4 章的表 4.1（元音数据四种方法的误分率）、表 4.2–4.3（南非心脏病数据的 logistic 回归）
# 以及图 4.13 的 L1 正则化路径上变量进入的顺序。运行：Rscript code/S05_tables.R（约 10 秒）
suppressMessages({library(MASS); library(nnet); library(glmnet)})
D <- "../common/data/ElemStatLearn/"
load(paste0(D, "vowel.train.RData")); load(paste0(D, "vowel.test.RData"))
tr <- vowel.train; te <- vowel.test; tr$y <- factor(tr$y); te$y <- factor(te$y)
err <- function(p, y) mean(p != y)
# 线性回归：对 11 列指示矩阵做最小二乘，取拟合值最大的一类（4.2 节）
Y <- model.matrix(~ y - 1, tr); X <- cbind(1, as.matrix(tr[, -1])); Xt <- cbind(1, as.matrix(te[, -1]))
B <- solve(crossprod(X), crossprod(X, Y))
lr <- c(err(max.col(X %*% B), as.integer(tr$y)), err(max.col(Xt %*% B), as.integer(te$y)))
ld <- lda(y ~ ., tr); qd <- qda(y ~ ., tr)
lda_e <- c(err(predict(ld, tr)$class, tr$y), err(predict(ld, te)$class, te$y))
qda_e <- c(err(predict(qd, tr)$class, tr$y), err(predict(qd, te)$class, te$y))
mn <- multinom(y ~ ., tr, trace = FALSE, maxit = 1000)
lg_e <- c(err(predict(mn, tr), tr$y), err(predict(mn, te), te$y))
tab41 <- rbind(`线性回归` = lr, LDA = lda_e, QDA = qda_e, logistic = lg_e)
colnames(tab41) <- c("训练", "测试"); cat("表 4.1（原书：0.48/0.67，0.32/0.56，0.01/0.53，0.22/0.51）\n"); print(round(tab41, 2))

load(paste0(D, "SAheart.RData"))
sa <- SAheart[, c("sbp", "tobacco", "ldl", "famhist", "obesity", "alcohol", "age", "chd")]
full <- glm(chd ~ ., binomial, sa)
cat("\n表 4.2（原书 famhist 0.939、Z = 4.178；obesity -0.035）\n")
print(round(cbind(coef = coef(full), se = sqrt(diag(vcov(full))), Z = coef(full) / sqrt(diag(vcov(full)))), 3))
step4 <- glm(chd ~ tobacco + ldl + famhist + age, binomial, sa)
cat("\n表 4.3（原书 tobacco 0.081、ldl 0.168、famhist 0.924、age 0.044）\n")
print(round(cbind(coef = coef(step4), se = sqrt(diag(vcov(step4))), Z = coef(step4) / sqrt(diag(vcov(step4)))), 3))
cat(sprintf("\n逐步删除用 AIC 的结果：%s\n", paste(attr(terms(step(full, trace = 0)), "term.labels"), collapse = ", ")))
# 单变量与多变量系数的对照：原书 4.4.2 节说 sbp 单独时显著、obesity 单独时为正
uni <- sapply(c("sbp", "obesity"), function(v) { f <- glm(reformulate(v, "chd"), binomial, sa); coef(summary(f))[2, c(1, 3)] })
cat("单变量 logistic（系数、Z）：\n"); print(round(uni, 3))

# 图 4.13：L1 正则化 logistic 回归（标准化输入）的变量进入顺序
Xs <- model.matrix(chd ~ . - 1, transform(sa, famhist = as.numeric(famhist == "Present")))
fit <- glmnet(scale(Xs), sa$chd, family = "binomial", standardize = FALSE)
first <- apply(as.matrix(fit$beta) != 0, 1, function(z) which(z)[1])
cat("\n图 4.13 变量进入顺序（原书图中：age 先进，接着 tobacco、famhist，再 ldl，最后 sbp、obesity、alcohol）：\n")
print(names(sort(first)))
