# S12 补充图数据（第 9 章），供 code/supfig_S12.py 使用。运行：在卷二目录下 Rscript code/S12_supfig_data.R（约半分钟）。
# 1. 向后拟合（算法 9.1）：sbp ~ f1(x1) + f2(x2)，每项用 smooth.spline(df = 4)，记录每一轮的 f1 和收敛速度；
#    三对预测变量的相关依次增大：age 与 alcohol、age 与 adiposity、obesity 与 adiposity。
# 2. 男生骨密度（bone）：原样本和 30 个自助样本上各拟合一棵 8 个终端结点的回归树（rpart）和一条平滑样条（df = 8）。
# 3. 南非心脏病 chd 的分类树：rpart 长满后的代价复杂度剪枝序列（嵌套子树的终端结点数、训练误分类率、交叉验证误差）。
suppressMessages(library(rpart))
load("../common/data/ElemStatLearn/SAheart.RData")
load("../common/data/ElemStatLearn/bone.RData")
dir.create("code/data", showWarnings = FALSE)

# ---------- 1. 向后拟合 ----------
backfit <- function(y, x1, x2, df = 4, ncycle = 25) {
  N <- length(y); alpha <- mean(y); f1 <- f2 <- rep(0, N)
  sm <- function(x, r) { s <- smooth.spline(x, r, df = df); v <- predict(s, x)$y; v - mean(v) }
  hist <- list(); chg <- numeric(ncycle)
  for (c in 1:ncycle) {
    eta_old <- f1 + f2
    f1 <- sm(x1, y - alpha - f2)
    f2 <- sm(x2, y - alpha - f1)
    chg[c] <- sqrt(mean((f1 + f2 - eta_old)^2))
    hist[[c]] <- f1
  }
  list(f1 = hist, chg = chg)
}
y <- SAheart$sbp
pairs <- list(c("age", "alcohol"), c("age", "adiposity"), c("obesity", "adiposity"))
conv <- data.frame()
for (p in pairs) {
  b <- backfit(y, SAheart[[p[1]]], SAheart[[p[2]]])
  r <- cor(SAheart[[p[1]]], SAheart[[p[2]]])
  conv <- rbind(conv, data.frame(pair = paste(p, collapse = "+"), rho = round(r, 2), cycle = seq_along(b$chg), change = b$chg))
  if (identical(p, c("age", "adiposity"))) {
    keep <- c(1, 2, 3, 25)
    fa <- data.frame(age = SAheart$age, sapply(keep, function(k) b$f1[[k]]))
    names(fa) <- c("age", paste0("cycle", keep))
    fa <- fa[order(fa$age), ]
    write.csv(fa, "code/data/S12_backfit_age.csv", row.names = FALSE)
    lin <- coef(lm(y ~ SAheart$age))[2]; lin2 <- coef(lm(y ~ SAheart$age + SAheart$adiposity))[2]
    cat(sprintf("age 的斜率：单独回归 %.3f，加 adiposity 后 %.3f mmHg/岁\n", lin, lin2))
    fr <- function(col) { v <- fa[[col]]; v[fa$age == max(fa$age)][1] - v[fa$age == min(fa$age)][1] }
    cat(sprintf("f_age(最大年龄) - f_age(最小年龄)：第 1 轮 %.1f，第 2 轮 %.1f，第 3 轮 %.1f，第 25 轮 %.1f\n",
                fr("cycle1"), fr("cycle2"), fr("cycle3"), fr("cycle25")))
  }
}
write.csv(conv, "code/data/S12_backfit_conv.csv", row.names = FALSE)
for (pp in unique(conv$pair)) {
  cc <- conv[conv$pair == pp, ]
  k <- which(cc$change < 1e-3 * cc$change[1])[1]
  cat(sprintf("%s（rho = %.2f）：第 2 轮变化 %.3f，降到第 1 轮的千分之一用了 %s 轮\n", pp, cc$rho[1], cc$change[2], k))
}

# ---------- 2. 骨密度：自助样本上的树与平滑样条 ----------
m <- bone[bone$gender == "male", c("age", "spnbmd")]
grid <- seq(min(m$age), max(m$age), length.out = 300)
set.seed(2026)
B <- 30; tr <- ss <- matrix(NA, length(grid), B + 1); nleaf <- integer(B + 1)
for (b in 0:B) {
  d <- if (b == 0) m else m[sample(nrow(m), replace = TRUE), ]
  # 树的大小固定为 8 个终端结点，与 df = 8 的平滑样条复杂度相当（自助样本里有重复观测，
  # 在自助样本内做交叉验证会偏向大树，所以不用交叉验证选大小）。
  t0 <- rpart(spnbmd ~ age, data = d, cp = 0, minsplit = 10, xval = 0)
  cpt <- t0$cptable; k <- which.min(abs(cpt[, "nsplit"] - 7))
  t1 <- prune(t0, cp = cpt[k, "CP"] * 1.0001)
  tr[, b + 1] <- predict(t1, data.frame(age = grid))
  nleaf[b + 1] <- sum(t1$frame$var == "<leaf>")
  ss[, b + 1] <- predict(smooth.spline(d$age, d$spnbmd, df = 8), grid)$y
}
colnames(tr) <- c("orig", paste0("b", 1:B)); colnames(ss) <- colnames(tr)
write.csv(data.frame(age = grid, tr), "code/data/S12_bone_tree.csv", row.names = FALSE)
write.csv(data.frame(age = grid, ss), "code/data/S12_bone_ss.csv", row.names = FALSE)
write.csv(m, "code/data/S12_bone_male.csv", row.names = FALSE)
sdt <- apply(tr[, -1], 1, sd); sds <- apply(ss[, -1], 1, sd)
cat(sprintf("骨密度：N = %d；原样本的树 %d 个终端结点；各自助样本树的终端结点数 %d–%d（中位数 %d）\n",
            nrow(m), nleaf[1], min(nleaf[-1]), max(nleaf[-1]), as.integer(median(nleaf[-1]))))
cat(sprintf("逐点标准差的平均：树 %.4f，平滑样条 %.4f（比值 %.1f）\n", mean(sdt), mean(sds), mean(sdt) / mean(sds)))

# ---------- 3. 南非心脏病：分类树的代价复杂度剪枝序列 ----------
d <- SAheart; d$chd <- factor(d$chd)
set.seed(9)
ft <- rpart(chd ~ ., data = d, method = "class", cp = 0, minsplit = 20, xval = 10)
cpt <- as.data.frame(ft$cptable)
root <- min(table(d$chd)) / nrow(d)
cpt$leaves <- cpt$nsplit + 1
cpt$train_err <- cpt$`rel error` * root
cpt$cv_err <- cpt$xerror * root
cpt$cv_se <- cpt$xstd * root
cpt$alpha <- cpt$CP * root
write.csv(cpt[, c("leaves", "train_err", "cv_err", "cv_se", "alpha")], "code/data/S12_saheart_prune.csv", row.names = FALSE)
cat(sprintf("SAheart 分类树：N = %d，根结点误分类率 %.3f；嵌套子树 %d 棵，终端结点数 %s\n",
            nrow(d), root, nrow(cpt), paste(cpt$leaves, collapse = ",")))
i <- which.min(cpt$cv_err); i1 <- which(cpt$cv_err <= cpt$cv_err[i] + cpt$cv_se[i])[1]
cat(sprintf("交叉验证误差最小：%d 个终端结点（%.3f）；1-SE 规则：%d 个终端结点\n", cpt$leaves[i], cpt$cv_err[i], cpt$leaves[i1]))
pt <- prune(ft, cp = cpt$CP[i1])
cat("1-SE 树的切分：\n"); print(pt)
