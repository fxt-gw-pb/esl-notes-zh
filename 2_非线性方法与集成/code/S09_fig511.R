# S09：复现图 5.11 的训练误差、测试误差和贝叶斯误差（ElemStatLearn 的 mixture.example）
# 每个坐标用 4 个自由度（含常数）：ns(x, df = 3) 加截距。
#   加性模型：1 + 3 + 3 = 7 个参数；张量积：(1 + 3) × (1 + 3) = 16 个参数。
# 测试误差按原书做法用真实条件概率在网格上积分：sum(marginal * P(误分 | x))，marginal 已归一化。
suppressMessages(library(splines))
load("../common/data/ElemStatLearn/mixture.example.RData")
m <- mixture.example
d <- data.frame(x1 = m$x[, 1], x2 = m$x[, 2], y = m$y)
g <- data.frame(x1 = m$xnew[, 1], x2 = m$xnew[, 2])
w <- m$marginal / sum(m$marginal)
err <- function(fit) {
  tr <- mean((fitted(fit) > 0.5) != d$y)
  ph <- predict(fit, g, type = "response")
  te <- sum(w * ifelse(ph > 0.5, 1 - m$prob, m$prob))
  c(参数个数 = length(coef(fit)), 训练误差 = round(tr, 3), 测试误差 = round(te, 3))
}
add <- glm(y ~ ns(x1, df = 3) + ns(x2, df = 3), family = binomial, data = d)
ten <- suppressWarnings(glm(y ~ ns(x1, df = 3) * ns(x2, df = 3), family = binomial, data = d))
bayes <- sum(w * pmin(m$prob, 1 - m$prob))
print(rbind(加性 = err(add), 张量积 = err(ten)))
cat("贝叶斯误差", round(bayes, 3), "\n")
cat("原书：加性 0.23 / 0.28，张量积 0.230 / 0.282，贝叶斯 0.21\n")
