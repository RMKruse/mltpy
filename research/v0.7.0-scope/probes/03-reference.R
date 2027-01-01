## Probe 03-reference: R values of score_test, robust_score_test, perm_test and
## PI/OVL/TV/L1/ROC, for 03-parity.py. All fits use a tight optimiser, since
## Z depends to first order on the nuisance parameters (03-score-test.R, part 4).
## Run: R_LIBS=<rlib> Rscript 03-reference.R <outdir>
suppressPackageStartupMessages({library("tram"); library("survival");
  library("sandwich"); library("coin"); library("multcomp")})
out <- commandArgs(TRUE)[1]; stopifnot(!is.na(out)); dir.create(out, FALSE, TRUE)
set.seed(3); n <- 240
d <- data.frame(trt = gl(2, 1, n, labels = c("A", "B")),
                s = factor(sample(c("u", "v"), n, TRUE)), x = round(runif(n, -1, 1), 6))
d$y <- round(exp(0.35 * (d$trt == "B") + 0.5 * d$x + rlogis(n) / 4), 6)
d$ev <- rbinom(n, 1, .75); d$ys <- Surv(d$y, d$ev)
sup <- c(min(d$y) - .05, max(d$y) + .05)
write.csv(data.frame(y = d$y, ev = d$ev, trt = as.integer(d$trt == "B"),
                     s = as.integer(d$s == "v"), x = d$x),
          file.path(out, "data.csv"), row.names = FALSE)
writeLines(format(sup, digits = 17), file.path(out, "support.txt"))
tight <- function(...) mltoptim(auglag = list(maxtry = 5, kkt2.check = FALSE,
  eps = 1e-13, itmax = 10000, method = "BFGS", control = NULL), spg = NULL, nloptr = NULL,
  constrOptim = NULL, nlminb = NULL)
opt <- tryCatch(mltoptim(abstol = 1e-14, reltol = 1e-14), error = function(e) tight())
A <- function(f, ...) f(..., data = d, order = 6, support = sup, bounds = c(-Inf, Inf) * 1,
                        optim = opt)
res <- list()
add <- function(model, what, v) res[[length(res) + 1]] <<-
  data.frame(model = model, what = what, i = seq_along(v), value = as.numeric(v))
ms <- list(
  colr = A(Colr, y ~ trt + x), boxcox = A(BoxCox, y ~ trt + x),
  lehmann = A(Lehmann, y ~ trt + x), coxph_rc = A(Coxph, ys ~ trt + x),
  colr_scaled = A(Colr, y ~ trt | trt))
for (k in names(ms)) {
  m <- ms[[k]]
  add(k, "loglik", logLik(m)); add(k, "coef", coef(m))
  for (p in intersect(c("trtB", "scl_trtB"), names(coef(m)))) {
    st <- suppressWarnings(score_test(m, p))
    add(k, paste0("score.Z:", p), st$statistic); add(k, paste0("score.ci:", p), st$conf.int)
    pt <- suppressWarnings(perm_test(m, p))
    add(k, paste0("perm.Z:", p), pt$statistic); add(k, paste0("perm.p:", p), pt$p.value)
    add(k, paste0("perm.ci:", p), pt$conf.int)
    m1 <- as.mlt(m); cf <- coef(m1); fx <- setNames(0, p)
    cf[] <- coef(update(m1, fixed = fx)); cf[p] <- 0
    add(k, paste0("null.theta:", p), cf)
  }
  if (k != "colr_scaled") {
    nd <- data.frame(trt = factor("B", levels = c("A", "B")), x = 0)
    rf <- data.frame(trt = factor("A", levels = c("A", "B")), x = 0)
    for (f in c("PI", "OVL", "TV", "L1")) {
      add(k, f, get(f)(m, newdata = nd, reference = rf))
      add(k, paste0(f, ".ci"), get(f)(m, newdata = nd, reference = rf, conf.level = .95)[1, c("Estimate", "lwr", "upr")])
    }
    add(k, "ROC", ROC(m, newdata = nd, reference = rf, prob = 1:9 / 10))
  }
}
res <- do.call("rbind", res); res$value <- format(res$value, digits = 17)
write.csv(res, file.path(out, "reference.csv"), row.names = FALSE, quote = FALSE)
cat("wrote", nrow(res), "values\n")
