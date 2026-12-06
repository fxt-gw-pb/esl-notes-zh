# 第 1 章例 1：两条手工规则在 spam 数据上的错误率；并导出补充图用的两列
# 数据：ElemStatLearn::spam（4601 封邮件；按 spambase 列序 A.19 = you，A.27 = george）
# 运行：在 code/ 目录下 Rscript ch1_spam.R
e <- new.env()
load("../../common/data/ElemStatLearn/spam.RData", envir = e)
d <- e$spam
you <- d$A.19; george <- d$A.27
# 核对列序：两类均值应与原书表 1.1 一致（george 0.00 / 1.27，you 2.26 / 1.27）
print(aggregate(cbind(george = george, you = you) ~ d$spam, FUN = function(v) round(mean(v), 2)))
r1 <- ifelse(george < 0.6 & you > 1.5, "spam", "email")
r2 <- ifelse(0.2 * you - 0.3 * george > 0, "spam", "email")
cat(sprintf("规则一错误率 %.3f，规则二错误率 %.3f\n", mean(r1 != d$spam), mean(r2 != d$spam)))
dir.create("data", showWarnings = FALSE)
write.csv(data.frame(you = you, george = george, spam = d$spam), "data/ch1_spam_george_you.csv", row.names = FALSE)
