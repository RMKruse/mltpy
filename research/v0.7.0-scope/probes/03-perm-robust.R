## Probe 03-perm-robust: one-sided directions, exact / Monte Carlo / block
## permutation and the robust score test of tram 1.4.7 (coin 1.4.6).
## Run: R_LIBS=<rlib> Rscript 03-perm-robust.R
suppressPackageStartupMessages({library("tram"); library("coin"); library("survival")})
options(digits = 8, warn = 1)
set.seed(5); n <- 60
d <- data.frame(trt = gl(2, 1, n, labels = c("A", "B")),
                s = factor(rep(c("u", "v", "w"), length.out = n)), x = rnorm(n))
d$y <- exp(0.5 * (d$trt == "B") + 0.3 * as.integer(d$s) + rlogis(n) / 4)
m <- BoxCox(y ~ trt, data = d)
cat("== 1. one-sided p-values; BoxCox, coef =", coef(m), "(positive effect)\n")
cat("Wald one-sided: less", pnorm(coef(m) / sqrt(vcov(m))), " greater",
    pnorm(-coef(m) / sqrt(vcov(m))), "\n")
for (a in c("less", "greater")) {
  s <- score_test(m, alternative = a); p <- perm_test(m, alternative = a)
  r <- suppressWarnings(robust_score_test(m, alternative = a, confint = TRUE))
  cat(sprintf("%-8s score p %.5g CI (%.3f, %.3f) | perm p %.5g CI (%.3f, %.3f) | robust p %.5g CI (%.3f, %.3f)\n",
    a, s$p.value, s$conf.int[1], s$conf.int[2], p$p.value, p$conf.int[1], p$conf.int[2],
    r$p.value, r$conf.int[1], r$conf.int[2]))
}

cat("\n== 2. asymptotic permutation test by hand (Strasser-Weber moments)\n")
m1 <- as.mlt(m); cf <- coef(m1); cf[] <- coef(update(m1, fixed = c(trtB = 0))); cf["trtB"] <- 0
coef(m1) <- cf
sw <- function(r, g, b = factor(rep(1, length(r)))) {
  p <- sapply(split(seq_along(r), b), function(i) {
    r <- r[i]; g <- g[i]; k <- length(i)
    c(sum(r * g), mean(r) * sum(g),
      mean((r - mean(r))^2) * (k * sum(g^2) - sum(g)^2) / (k - 1)) })
  q <- rowSums(p); (q[1] - q[2]) / sqrt(q[3])
}
g <- as.numeric(d$trt == "B"); r <- residuals(m1)
z <- sw(r, g)
p <- perm_test(m)
cat("hand Z", z, "p", 2 * pnorm(-abs(z)), "| perm_test Z", p$statistic, "p", p$p.value, "\n")

cat("\n== 3. exact and Monte Carlo\n")
i <- c(1:8, 11:18); ds <- d[i, ]
ms <- suppressWarnings(BoxCox(y ~ trt, data = ds, order = 3))
pe <- perm_test(ms, distribution = "exact")
q1 <- as.mlt(ms); cf <- coef(q1); cf[] <- coef(update(q1, fixed = c(trtB = 0))); cf["trtB"] <- 0
coef(q1) <- cf; r <- residuals(q1); gs <- as.numeric(ds$trt == "B")
cb <- combn(length(r), sum(gs)); tt <- colSums(matrix(r[cb], nrow = sum(gs)))
mu <- mean(r) * sum(gs); t0 <- sum(r * gs)
cat("coin exact p", pe$p.value, "| full enumeration p",
    mean(abs(tt - mu) >= abs(t0 - mu) - 1e-9), "| asymptotic p", perm_test(ms)$p.value, "\n")
cat("exact CI", c(pe$conf.int), "achieved level", attr(pe$conf.int, "achieved.conf.level"), "\n")
set.seed(1); pm <- perm_test(ms, distribution = approximate(nresample = 1e4))
cat("Monte Carlo p", c(pm$p.value), "CI", c(pm$conf.int), "\n")
pr <- tryCatch(perm_test(BoxCox(y ~ x, data = ds, order = 3), distribution = "exact")$p.value,
               error = function(e) conditionMessage(e))
cat("exact with continuous x:", pr, "\n")

cat("\n== 4. stratified model: block permutation\n")
mb <- BoxCox(y | 0 + s ~ trt, data = d, order = 3)
q1 <- as.mlt(mb); cf <- coef(q1); cf[] <- coef(update(q1, fixed = c(trtB = 0))); cf["trtB"] <- 0
coef(q1) <- cf; r <- residuals(q1)
cat("blocked: perm_test Z", perm_test(mb)$statistic, "hand", sw(r, g, d$s),
    "| unblocked: perm_test Z", perm_test(mb, block_permutation = FALSE)$statistic,
    "hand", sw(r, g), "\n")
mx <- BoxCox(y | x ~ trt, data = d, order = 3)
cat("continuous interacting x, blocks = every x value:", tryCatch(
  perm_test(mx, confint = FALSE)$statistic, error = function(e) conditionMessage(e)), "\n")
wt <- BoxCox(y ~ trt, data = d, weights = runif(n, .5, 1.5))
cat("non-integer weights:", tryCatch(perm_test(wt)$p.value, error = function(e) conditionMessage(e)), "\n")

cat("\n== 5. robust_score_test with the lm() fallback, by hand\n")
m2 <- BoxCox(y ~ trt + x, data = d)
rb <- suppressWarnings(robust_score_test(m2, "trtB", confint = TRUE))
q1 <- as.mlt(m2); cf <- coef(update(q1, fixed = c(trtB = 0))); 
print(cf["trtB"]); coef(q1) <- cf
rx <- residuals(lm(g ~ d$x)); L <- residuals(q1) * rx
cat("robust Z", rb$statistic, "hand", sqrt(n) * mean(L) / sd(L), "CI", c(rb$conf.int),
    "estimate", rb$estimate, "| ranger available:", requireNamespace("ranger", quietly = TRUE), "\n")
m3 <- BoxCox(y | 0 + s ~ trt + x, data = d, order = 3)
rb3 <- tryCatch(suppressWarnings(robust_score_test(m3, "trtB"))$statistic, error = function(e) conditionMessage(e))
cat("stratified robust Z", rb3, "\n")
m4 <- BoxCox(y ~ trt + x | trt, data = d, order = 3)
for (p in names(coef(m4))) cat("scaled, parm", p, ":", tryCatch(suppressWarnings(
  robust_score_test(m4, p))$statistic, error = function(e) conditionMessage(e)), "\n")
