## Probe 03-gaps: points 03-score-test.R and 03-perm-robust.R left open.
## Run: R_LIBS=<rlib> Rscript 03-gaps.R <refdir>
suppressPackageStartupMessages({library("tram"); library("coin"); library("sandwich")})
options(digits = 8, warn = 1); out <- commandArgs(TRUE)[1]
tr <- function(e) tryCatch(e, error = function(c) paste("ERROR:", conditionMessage(c)))
set.seed(5); n <- 60
d <- data.frame(trt = gl(2, 1, n, labels = c("A", "B")), x = runif(n))
d$y <- exp(0.5 * (d$trt == "B") + rlogis(n) / 4); d$z <- as.numeric(d$trt == "B")
cat("== 1. directions with a negative coefficient\n")
m <- Colr(y ~ trt, data = d); w <- coef(m) / sqrt(c(vcov(m))); cat("coef", coef(m), "\n")
for (a in c("less", "greater")) cat(sprintf("%-8s Wald %.4g score %.4g perm %.4g robust %.4g\n", a,
  if (a == "less") pnorm(w) else pnorm(-w), score_test(m, alternative = a, confint = FALSE)$p.value,
  perm_test(m, alternative = a, confint = FALSE)$p.value,
  suppressWarnings(robust_score_test(m, alternative = a))$p.value))
cat("\n== 2. Aareg (exponential link), numeric covariate\n")
ma <- tr(suppressWarnings(Aareg(y ~ z, data = d)))
if (is.character(ma)) cat(ma, "\n") else {
  cat("coef", coef(ma), "\n")
  s <- tr(suppressWarnings(score_test(ma, names(coef(ma))[1])))
  cat("score_test:", if (is.character(s)) s else c(s$statistic, s$p.value, s$conf.int), "\n")
  cat("PI:", tr(PI(ma, newdata = data.frame(z = 1), reference = data.frame(z = 0))), "\n") }
cat("\n== 3. asymptotic permutation interval: lower quantile stepped down?\n")
p <- perm_test(m); m1 <- as.mlt(m); cf <- coef(m1); cf[] <- coef(update(m1, fixed = c(trtB = 0))); cf["trtB"] <- 0
coef(m1) <- cf; r0 <- residuals(m1) * sqrt(solve(Hessian(m1))["trtB", "trtB"])
it <- independence_test(r0 ~ relevel(factor(d$z), "1"), teststat = "scalar")
q <- qperm(it, .025); cat("pperm(qperm(.025)) - .025 =", pperm(it, q) - .025, "| support:", head(support(it), 2), "\n")
cat("achieved level", attr(p$conf.int, "achieved.conf.level"), "\n")
cat("\n== 4. export for scipy.stats.permutation_test\n")
i <- 1:16; r <- r0[i]; g <- d$z[i]
e <- independence_test(r ~ factor(g), teststat = "scalar", distribution = "exact")
cat("coin exact p", c(pvalue(e)), "\n")
write.csv(data.frame(r = r, g = g, p = c(pvalue(e))), file.path(out, "exact.csv"), row.names = FALSE)
