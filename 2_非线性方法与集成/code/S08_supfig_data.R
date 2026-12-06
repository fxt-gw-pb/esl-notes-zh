# S08 补充图数据：南非心脏病数据（表 5.1 的最终模型）中 sbp、obesity 的比值比曲线
# 比值比以临床参照点为基准：sbp = 120 mmHg，obesity（BMI）= 25；95% 置信带用对比的方差
#   (h(x) - h(x_ref))^T Sigma_jj (h(x) - h(x_ref))，所以在参照点处宽度为 0。
# 同时给出第 4 章线性 logistic 模型（7 个变量都取线性）中同一变量的比值比，作对照。
# 输出 code/data/S08_saheart_or.csv。运行：Rscript code/S08_supfig_data.R（几秒）。
suppressMessages(library(splines))
load("../common/data/ElemStatLearn/SAheart.RData")
d <- SAheart
fit <- glm(chd ~ ns(sbp, 4) + ns(tobacco, 4) + ns(ldl, 4) + famhist + ns(obesity, 4) + ns(age, 4),
           family = binomial, data = d)
lin <- glm(chd ~ sbp + tobacco + ldl + famhist + obesity + alcohol + age, family = binomial, data = d)
V <- vcov(fit); b <- coef(fit)
out <- NULL
for (v in c("sbp", "obesity")) {
  ref <- c(sbp = 120, obesity = 25)[v]
  g <- seq(quantile(d[[v]], 0.01), quantile(d[[v]], 0.99), length = 200)
  basis <- ns(d[[v]], 4)                                     # 与拟合时相同的结点
  Hg <- predict(basis, g); Hr <- predict(basis, ref)
  idx <- grep(paste0("ns\\(", v), names(b))
  D <- sweep(Hg, 2, Hr)                                      # h(x) - h(x_ref)
  eta <- drop(D %*% b[idx]); se <- sqrt(rowSums((D %*% V[idx, idx]) * D))
  out <- rbind(out, data.frame(var = v, x = g, or = exp(eta), lo = exp(eta - 1.96 * se), hi = exp(eta + 1.96 * se),
                               or_lin = exp(coef(lin)[v] * (g - ref))))
}
write.csv(out, "code/data/S08_saheart_or.csv", row.names = FALSE)
write.csv(d[, c("sbp", "obesity", "chd")], "code/data/S08_saheart_rug.csv", row.names = FALSE)
for (v in c("sbp", "obesity")) { s <- subset(out, var == v); i <- c(1, which.min(abs(s$x - c(sbp = 120, obesity = 25)[v])), nrow(s))
  cat(v, "：x =", round(s$x[i], 1), " OR =", round(s$or[i], 2), " 下限 =", round(s$lo[i], 2), " 上限 =", round(s$hi[i], 2), " 线性 OR =", round(s$or_lin[i], 2), "\n") }

# 骨密度数据（图 5.6）：导出供 Python 画 lambda 与 df 的图；顺带核对原书 lambda ≈ 0.00022（df = 12）
load("../common/data/ElemStatLearn/bone.RData")
write.csv(bone, "code/data/S08_bone.csv", row.names = FALSE)
for (g in c("male", "female")) { b <- subset(bone, gender == g); s <- smooth.spline(b$age, b$spnbmd, df = 12)
  cat("bone", g, nrow(b), "例：smooth.spline(df = 12) 的 lambda =", signif(s$lambda, 3), "\n") }
