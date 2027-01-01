# R3: direction of the one-sided tests in tram, for every class (negative TRUE / FALSE)
# and both signs of the effect. Yardsticks: Wald z of coef() and the signed root of the
# likelihood ratio, both in the direction "greater" = coefficient above nullvalue.
suppressMessages({library(tram); library(survival); library(coin)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")),
    "ranger", requireNamespace("ranger", quietly = TRUE), "\n")
set.seed(20270101); n <- 150
base <- data.frame(g = factor(rep(0:1, length.out = n)), v = runif(n)); E <- rlogis(n)
fits <- function(s) {                     # s = shift of the response for g = 1
  d <- base; d$y <- 3 + s * (d$g == "1") + .5 * d$v + E; d$y <- d$y - min(d$y) + 1
  d$o <- cut(d$y, quantile(d$y, 0:4 / 4), include.lowest = TRUE, ordered_result = TRUE)
  d <<- d
  list(BoxCox = BoxCox(y ~ g + v, data = d, order = 4), Lm = Lm(y ~ g + v, data = d),
       Colr = Colr(y ~ g + v, data = d, order = 4), Coxph = Coxph(y ~ g + v, data = d, order = 4),
       Lehmann = Lehmann(y ~ g + v, data = d, order = 4),
       Survreg = Survreg(y ~ g + v, data = d), Polr = Polr(o ~ g + v, data = d, method = "logistic"))
}
p1 <- function(f, m, a) tryCatch(suppressWarnings(suppressMessages(
  f(m, parm = "g1", alternative = a, confint = FALSE)))$p.value, error = function(e) NA)
cat(sprintf("%-8s %-5s %7s | %-7s | %9s %9s | %9s %9s %9s\n", "class", "neg", "beta", "alt", "Wald", "LR root",
            "score", "perm", "robust"))
for (s in c(-1.2, 1.2)) { L <- fits(s)
  for (k in names(L)) { m <- L[[k]]; b <- coef(m)["g1"]
    z <- b / sqrt(vcov(m)["g1", "g1"])
    fx <- c(g1 = 0); r <- sign(b) * sqrt(max(0, 2 * (logLik(m) - logLik(update(as.mlt(m), fixed = fx)))))
    for (a in c("greater", "less")) { lt <- a == "less"
      cat(sprintf("%-8s %-5s %7.3f | %-7s | %9.2g %9.2g | %9.2g %9.2g %9.2g\n", k, m$negative, b, a,
        pnorm(z, lower.tail = lt), pnorm(r, lower.tail = lt), p1(score_test, m, a), p1(perm_test, m, a), p1(robust_score_test, m, a)))
    } } }
cat("\nIntervals that go with alternative = \"greater\" / \"less\" (last Colr fit, beta > 0 or < 0)\n")
for (s in c(-1.2, 1.2)) { m <- fits(s)$Colr; for (a in c("greater", "less")) {
  q <- suppressWarnings(score_test(m, parm = "g1", alternative = a)); pt <- suppressWarnings(perm_test(m, parm = "g1", alternative = a))
  rb <- suppressWarnings(robust_score_test(m, parm = "g1", alternative = a, confint = TRUE))
  cat(sprintf("beta %6.3f %-7s score p=%.2g CI (%.3f, %.3f) | perm p=%.2g CI (%.3f, %.3f) | robust p=%.2g CI (%.3f, %.3f)\n", coef(m)["g1"], a,
      q$p.value, q$conf.int[1], q$conf.int[2], pt$p.value, pt$conf.int[1], pt$conf.int[2], rb$p.value, rb$conf.int[1], rb$conf.int[2])) } }
cat("\nscore_test for survival::coxph and glm (same code pattern)\n")
for (s in c(-1.2, 1.2)) { fits(s); cx <- coxph(Surv(y) ~ g + v, data = d); gl <- glm(I(y > median(y)) ~ g + v, data = d, family = binomial())
  for (a in c("greater", "less")) cat(sprintf("%6.3f %-7s coxph %.2g (Wald %.2g) | glm %6.3f %.2g (Wald %.2g)\n", coef(cx)["g1"], a,
     p1(score_test, cx, a), pnorm(coef(cx)["g1"] / sqrt(vcov(cx)["g1", "g1"]), lower.tail = a == "less"),
     coef(gl)["g1"], p1(score_test, gl, a), pnorm(coef(gl)["g1"] / sqrt(vcov(gl)["g1", "g1"]), lower.tail = a == "less"))) }
cat("\nThe two-sided fall-back convention, coin itself: y larger in group 1\n")
q <- independence_test(d$y ~ relevel(d$g, "1"), alternative = "greater"); cat("coin greater p =", pvalue(q), "\n")
