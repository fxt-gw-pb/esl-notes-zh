# S04：用 prostate 数据复现 ESL 3.5、3.8 节的图 3.17、图 3.19
# 运行：Rscript code/S04_prostate.R（几秒钟；需要 lars 包）
load("../common/data/ElemStatLearn/prostate.RData")
vars <- names(prostate)[1:8]
tr   <- prostate$train                       # 训练集 67 例
X    <- scale(prostate[, vars])[tr, ]        # 用全部 97 例标准化（这样才与表 3.2 的系数一致）
X    <- scale(X, scale = FALSE)              # 再按训练集中心化
y    <- prostate$lpsa[tr] - mean(prostate$lpsa[tr])
N    <- nrow(X); p <- ncol(X)

# ---- 图 3.17：岭回归的收缩因子 d_j^2/(d_j^2 + lambda)，取图 3.7 选定的 df = 5 ----
d  <- svd(X)$d
df <- function(lam) sum(d^2 / (d^2 + lam))   # 式 (3.50)
lam5 <- uniroot(function(l) df(l) - 5, c(0, 1e4))$root
cat(sprintf("df(lambda) = 5 时 lambda = %.2f\n", lam5))
cat("岭回归收缩因子（主成分 1..8）：", sprintf("%.2f", d^2 / (d^2 + lam5)), "\n")
cat("PCR（M = 7）：", c(rep(1, 7), 0), "\n")
# 原书图 3.17 中岭回归 8 个点的纵坐标（从原书 PDF 的矢量坐标读出）
fig317 <- c(0.881, 0.770, 0.684, 0.568, 0.485, 0.452, 0.370, 0.274)
cat(sprintf("原书图 3.17 的点之和 = %.2f，即它对应 df 约 %.2f，而不是 5\n", sum(fig317), sum(fig317)))
lam_fig <- optimize(function(l) sum((d^2 / (d^2 + l) - fig317)^2), c(0, 500))$minimum
cat(sprintf("最接近原书图的 lambda = %.1f，df = %.2f，收缩因子：", lam_fig, df(lam_fig)),
    sprintf("%.2f", d^2 / (d^2 + lam_fig)), "\n")
# 核对 df = 5 确实是表 3.3 的岭回归（图 3.7 选定的模型）
b_r5 <- drop(svd(X)$v %*% (d / (d^2 + lam5) * crossprod(svd(X)$u, y)))
cat("df = 5 的岭回归系数：", sprintf("%.3f", b_r5), "\n（表 3.3 岭回归列：0.420 0.238 -0.046 0.162 0.227 0.000 0.040 0.133）\n")

# ---- 图 3.19 左：增量前向分段回归 FS_eps，eps = 0.01（算法 3.4）----
fs_eps <- function(X, y, eps = 0.01, maxit = 1000) {
  beta <- rep(0, ncol(X)); r <- y; path <- matrix(0, maxit, ncol(X))
  for (k in 1:maxit) {
    cc <- drop(crossprod(X, r))              # <x_j, r>
    j  <- which.max(abs(cc))
    beta[j] <- beta[j] + eps * sign(cc[j])
    r <- r - eps * sign(cc[j]) * X[, j]
    path[k, ] <- beta
  }
  path
}
path <- fs_eps(X, y)
# 第一次出现“同一个变量来回加减”（系数在一点附近振荡）的迭代步，大约就是收敛处
osc <- which(rowSums(abs(path[-(1:2), ] - path[1:(nrow(path) - 2), ])) == 0)[1] + 2
cat(sprintf("FS_eps 在第 %d 步左右开始来回振荡；此时系数：\n", osc))
b_ls <- coef(lm(y ~ X - 1))
print(round(rbind(FS_eps = path[osc, ], LS = b_ls), 2))
cat(sprintf("最小二乘系数的 L1 范数 = %.2f，即 eps = 0.01 时约需 %d 步\n",
            sum(abs(b_ls)), round(sum(abs(b_ls)) / 0.01)))

# 算法 3.4 原文要求单位范数；那样系数放大约 8 倍，eps = 0.01 要走的步数也多得多
Xn <- sweep(X, 2, sqrt(colSums(X^2)), "/")
pn <- fs_eps(Xn, y, maxit = 5000)
osc_n <- which(rowSums(abs(pn[-(1:2), ] - pn[1:(nrow(pn) - 2), ])) == 0)[1] + 2
cat(sprintf("按单位范数标准化：各列范数 %s；LS 系数 L1 范数 %.1f；第 %d 步开始振荡\n",
            paste(sprintf("%.2f", sqrt(colSums(X^2))), collapse = " "),
            sum(abs(coef(lm(y ~ Xn - 1)))), osc_n))

# ---- 图 3.19 右：FS_0（算法 3.2b）与 lasso 路径相同 ----
library(lars)
f0 <- lars(X, y, type = "forward.stagewise", normalize = FALSE, intercept = FALSE)
la <- lars(X, y, type = "lasso",             normalize = FALSE, intercept = FALSE)
cat(sprintf("FS_0 路径的拐点数 %d，lasso 路径的拐点数 %d\n", nrow(coef(f0)), nrow(coef(la))))
cat(sprintf("两条路径各拐点系数的最大差 = %.2e\n", max(abs(coef(f0) - coef(la)))))
cat(sprintf("终点 L1 弧长 = %.2f（图 3.19 右图横轴到约 2.2）\n", sum(abs(coef(la)[nrow(coef(la)), ]))))

# ---- 给补充图脚本 code/supfig_S04.py 用：标准化后的训练集（未中心化） ----
out <- data.frame(scale(prostate[, vars])[tr, ], lpsa = prostate$lpsa[tr])
write.csv(out, "code/data/S04_prostate_train.csv", row.names = FALSE)
