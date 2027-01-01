## Probe 03-score-test: what tram::score_test computes, on which models, and
## how exactly. tram 1.4.7, mlt 1.8.4.
## Run: R_LIBS=<rlib> Rscript 03-score-test.R
suppressPackageStartupMessages({library("tram"); library("survival"); library("sandwich")})
options(digits = 10, warn = 1)
set.seed(1)
n <- 200
d <- data.frame(trt = gl(2, n / 2, labels = c("A", "B")),
                s = factor(sample(c("u", "v"), n, replace = TRUE)),
                x = runif(n, -1, 1))
d$y <- exp(0.4 * (d$trt == "B") + 0.5 * d$x + 0.3 * (d$s == "v") +
           (1 + 0.3 * (d$s == "v")) * rlogis(n) / 3)
d$ev <- rbinom(n, 1, 0.75)
d$ys <- Surv(d$y, d$ev)
d$o <- cut(d$y, quantile(d$y, 0:5 / 5), include.lowest = TRUE, ordered_result = TRUE)

cat("== 1. hand computation of Z, sign, one-sided p-values (Colr y ~ trt + x)\n")
m <- Colr(y ~ trt + x, data = d)
hand <- function(m, p, b = 0) {
  m1 <- as.mlt(m); fx <- setNames(b, p)
  cf <- coef(m1); cf[] <- coef(update(m1, fixed = fx)); cf[p] <- b
  dl <- numDeriv::grad(function(v) { q <- cf; q[p] <- v; c(logLik(m1, parm = q)) }, b)
  H <- Hessian(m1, parm = cf)
  c(estfun_sum = sum(estfun(m1, parm = cf)[, p]), dloglik = dl,
    Z = sum(estfun(m1, parm = cf)[, p]) * sqrt(solve(H)[p, p]),
    resid_x = sum(residuals(m1, parm = cf) * model.matrix(m)[, p]))
}
print(coef(m)); print(hand(m, "trtB"))
st <- score_test(m, "trtB")
print(c(st$statistic, p = st$p.value)); print(c(st$conf.int))
for (a in c("less", "greater")) {
  s1 <- score_test(m, "trtB", alternative = a, confint = FALSE)
  s2 <- score_test(m, "trtB", alternative = a, nullvalue = 2, confint = FALSE)
  cat(a, ": null 0 Z =", s1$statistic, "p =", s1$p.value,
      "| null 2 Z =", s2$statistic, "p =", s2$p.value, "\n")
}
cat("wald z:", coef(m)["trtB"] / sqrt(vcov(m)["trtB", "trtB"]), "\n")

cat("\n== 2. CI: spline inversion against a root search and against Wald\n")
sc <- function(b) hand(m, "trtB", b)[["Z"]]
est <- coef(m)[["trtB"]]
rt <- sapply(qnorm(c(.025, .975)), function(q)
  uniroot(function(b) sc(b) - q, est + c(-1.5, 1.5), tol = 1e-10)$root)
print(rbind(score_test = c(st$conf.int), root = rt,
            wald = c(confint(m)["trtB", ])))

cat("\n== 3. which models work\n")
try_it <- function(lab, expr, parm = NULL) {
  r <- tryCatch({
    m <- suppressWarnings(eval(expr))
    p <- if (is.null(parm)) names(coef(m)) else parm
    s <- suppressWarnings(score_test(m, p))
    if (inherits(s, "htest")) { s <- list(s); names(s) <- p }
    paste(sapply(names(s), function(k) sprintf("%s Z=%.6f p=%.4g CI=[%.4f, %.4f]",
          k, s[[k]]$statistic, s[[k]]$p.value, s[[k]]$conf.int[1],
          s[[k]]$conf.int[2])), collapse = "\n      ")
  }, error = function(e) paste("ERROR:", conditionMessage(e)))
  cat(lab, "\n     ", r, "\n")
}
try_it("BoxCox shift", quote(BoxCox(y ~ trt, data = d)))
try_it("Colr stratified (y | 0 + s ~ trt)", quote(Colr(y | 0 + s ~ trt, data = d)))
try_it("Colr continuous interaction (y | x ~ trt)", quote(Colr(y | x ~ trt, data = d)))
try_it("Colr trt interacting only (y | trt ~ 1), parm trtB", quote(Colr(y | trt ~ 1, data = d)), "trtB")
try_it("Colr trt interacting + x (y | trt ~ x)", quote(Colr(y | trt ~ x, data = d)))
try_it("Colr scaled (y ~ trt | trt)", quote(Colr(y ~ trt | trt, data = d)))
try_it("BoxCox stratified scaled (y | 0 + s ~ trt | trt)", quote(BoxCox(y | 0 + s ~ trt | trt, data = d)))
try_it("Coxph right-censored stratified", quote(Coxph(ys | 0 + s ~ trt, data = d)))
try_it("Lehmann", quote(Lehmann(y ~ trt, data = d)))
try_it("Lm", quote(Lm(y ~ trt, data = d)))
try_it("Survreg right-censored", quote(Survreg(ys ~ trt, data = d)))
try_it("Polr", quote(Polr(o ~ trt, data = d)))
try_it("Aareg (exponential)", quote(Aareg(ys ~ trt, data = d)))

cat("\n== 4. optimiser noise in Z: default auglag against a tight one\n")
tight <- mltoptim(auglag = list(maxtry = 5, kkt2.check = FALSE, eps = 1e-12, itmax = 5000,
  method = "BFGS"), spg = NULL, nloptr = NULL, constrOptim = NULL, nlminb = NULL)
mt <- Colr(y ~ trt + x, data = d, optim = tight)
stt <- score_test(mt, "trtB")
print(rbind(default = c(st$statistic, st$conf.int), tight = c(stt$statistic, stt$conf.int)),
      digits = 12)
cat("relative difference:", abs(c(st$statistic, st$conf.int) / c(stt$statistic, stt$conf.int) - 1), "\n")
saveRDS(list(d = d, st = st, stt = stt), file.path(tempdir(), "x.rds"))
