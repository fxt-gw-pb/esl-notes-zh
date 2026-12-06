# S09 补充图数据：导出南非心脏病数据的 age、sbp、obesity、chd，供 code/supfig_S09.py 使用。
# 顺带用 mgcv（REML 选平滑参数）拟合 chd ~ s(sbp)，看数据本身支持多少非线性。
load("../common/data/ElemStatLearn/SAheart.RData")
write.csv(SAheart[, c("age", "sbp", "obesity", "chd")], "code/data/S09_saheart.csv", row.names = FALSE)
suppressMessages(library(mgcv))
f <- gam(chd ~ s(sbp, bs = "cr", k = 20), family = binomial, data = SAheart, method = "REML")
cat("mgcv REML：sbp 平滑项 edf =", round(sum(f$edf[-1]), 2), "；sbp = 110/140/180 时拟合概率 =",
    round(predict(f, data.frame(sbp = c(110, 140, 180)), type = "response"), 3), "\n")
