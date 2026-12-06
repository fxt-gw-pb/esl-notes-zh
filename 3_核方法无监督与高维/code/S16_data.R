# S16 补充图用的数据：把 ElemStatLearn 的 RData 导出成 CSV（Python 画图脚本读）。
# 运行：Rscript code/S16_data.R（几秒）
load("../common/data/ElemStatLearn/SAheart.RData")
write.csv(SAheart, "code/data/S16_saheart.csv", row.names = FALSE)
load("../common/data/ElemStatLearn/mixture.example.RData")
me <- mixture.example
write.csv(data.frame(x1 = me$x[, 1], x2 = me$x[, 2], y = me$y), "code/data/S16_mixture_train.csv", row.names = FALSE)
write.csv(data.frame(x1 = me$xnew[, 1], x2 = me$xnew[, 2], prob = me$prob, marginal = me$marginal),
          "code/data/S16_mixture_grid.csv", row.names = FALSE)
cat("SAheart", dim(SAheart), "; mixture train", dim(me$x), "; grid", nrow(me$xnew), "\n")
