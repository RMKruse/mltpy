## Probe 03-effect-measures: PI / OVL / TV / L1 / ROC of tram 1.4.7.
## Run: R_LIBS=<rlib> Rscript 03-effect-measures.R
suppressPackageStartupMessages({library("tram"); library("survival"); library("multcomp")})
options(digits = 8, warn = 1)
tr <- function(e) tryCatch(e, error = function(c) paste("ERROR:", conditionMessage(c)))
links <- c("normal", "logistic", "minimum extreme value", "maximum extreme value")
set.seed(7); n <- 200
d <- data.frame(trt = gl(2, 1, n, labels = c("A", "B")), g = gl(2, 2, n, labels = c("u", "v")),
                x = runif(n))
d$y <- exp(0.5 * (d$trt == "B") + 0.3 * (d$g == "v") + (1 + (d$trt == "B")) * rlogis(n) / 5)
nd <- d[2, ]; nd$x <- .5; nd$g[] <- "u"; rf <- nd; rf$trt[] <- "A"; print(rbind(nd, rf)[, 1:3])

cat("\n== 1. closed forms against numerical integration, b = 0.8\n")
for (l in links) {
  pf <- tram:::.pfun(l); qf <- tram:::.qfun(l); b <- .8
  df <- switch(l, normal = dnorm, logistic = dlogis,
    "minimum extreme value" = function(z) exp(z - exp(z)), function(z) exp(-z - exp(-z)))
  pi <- integrate(function(z) pf(z + b) * df(z), -30, 30, rel.tol = 1e-12)$value
  ov <- integrate(function(z) pmin(df(z + b), df(z)), -30, 30, rel.tol = 1e-10, subdivisions = 1000)$value
  cat(sprintf("%-23s PI %.10f int %.10f | OVL %.8f int %.8f\n", l, PI(b, link = l), pi, OVL(b, link = l), ov))
}
cat("other links:", tr(PI(.5, link = "exponential")), "|", tr(PI(.5, link = "cauchy")), "\n")

cat("\n== 2. numerical accuracy near 0 and in the tail (logistic PI, true value 0.5 + b/6)\n")
for (b in c(1e-3, 1e-5, 1e-7, 1e-8, 1e-12, 1e-15)) cat(sprintf("b=%g PI=%.12f true=%.12f\n", b, PI(b), .5 + b / 6))
cat("b = 400:", PI(400), " b = -400:", PI(-400), " b = 800:", PI(800), "\n")
cat("OVL gompertz b=1e-8:", OVL(1e-8, link = links[3]), " b=800:", OVL(800, link = links[3]), "\n")

cat("\n== 3. sign with reference = newdata, with and without conf.level\n")
m <- Colr(y ~ trt, data = d); n2 <- rbind(nd, rf); cat("coef", coef(m), "\n")
cat("no CI:", c(PI(m, newdata = n2, reference = n2)), "\n"); print(PI(m, newdata = n2, reference = n2, conf.level = .95)[, 1:3])
cat("reference = NULL:", c(PI(m, newdata = n2, reference = NULL)), "| swapped rows:", c(PI(m, newdata = n2[2:1, ], reference = NULL)), "\n")

cat("\n== 4. conf.level is a switch, not the level\n")
for (cl in c(.5, .9, .95, .999)) cat("conf.level", cl, ":", PI(m, newdata = nd, reference = rf, conf.level = cl)[1, ], "\n")
cat("level = .5 through ...:", PI(m, newdata = nd, reference = rf, conf.level = .95, level = .5)[1, ], "\n")
cat("Wald by hand 95 %:", PI(-(coef(m) + c(0, 1, -1) * qnorm(.975) * sqrt(c(vcov(m))))), "\n")
cat("TV CI (Estimate, lwr, upr):", TV(m, newdata = nd, reference = rf, conf.level = .95)[1, ], "\n")

cat("\n== 5. simultaneous intervals: seed dependence (5 profiles)\n")
mx <- Colr(y ~ trt * x, data = d)
n5 <- nd[rep(1, 5), ]; n5$x <- seq(.1, .9, len = 5); r5 <- n5; r5$trt[] <- "A"
f <- function(s) { set.seed(s); PI(mx, newdata = n5, reference = r5, one2one = TRUE, conf.level = .95)[, "lwr"] }
print(rbind(seed1 = f(1), seed2 = f(2), diff = f(1) - f(2),
  pointwise = PI(mx, newdata = n5, reference = r5, one2one = TRUE, conf.level = .95, calpha = univariate_calpha())[, "lwr"]))

cat("\n== 6. model classes\n")
run <- function(lab, e) cat(sprintf("%-42s %s\n", lab, paste(format(tr(e)), collapse = " ")))
run("stratified y | 0 + g ~ trt", PI(Colr(y | 0 + g ~ trt, data = d), newdata = nd, reference = rf, conf.level = .95)[1, ])
run("stratified, different strata (u vs v)", { v <- rf; v$g[] <- "v"; PI(Colr(y | 0 + g ~ trt, data = d), newdata = nd, reference = v, conf.level = .95)[1, ] })
run("trt interacting only y | trt ~ 1", PI(Colr(y | trt ~ 1, data = d), newdata = nd, reference = rf))
run("trt interacting, y | trt ~ x", PI(Colr(y | trt ~ x, data = d), newdata = nd, reference = rf))
run("scaled y ~ trt | trt", PI(Colr(y ~ trt | trt, data = d), newdata = nd, reference = rf))
run("scaled OVL", OVL(BoxCox(y ~ trt | trt, data = d), newdata = nd, reference = rf))
run("scaled ROC", ROC(BoxCox(y ~ trt | trt, data = d), newdata = nd, reference = rf))
run("plain mlt fit", PI(as.mlt(Colr(y ~ trt, data = d)), newdata = nd, reference = rf))
run("Aareg", PI(suppressWarnings(Aareg(y ~ x, data = d)), newdata = nd, reference = rf))
d$o <- cut(d$y, quantile(d$y, 0:4 / 4), include.lowest = TRUE, ordered_result = TRUE)
run("Polr (ordinal, continuous-Y formula)", PI(Polr(o ~ trt, data = d), newdata = nd, reference = rf))
cat("\n== 7. what the crossing hides: true PI of the simulated design by group\n")
yA <- d$y[d$trt == "A"]; yB <- d$y[d$trt == "B"]
cat("empirical P(yA <= yB):", mean(outer(yA, yB, "<=")), " shift-model PI:", PI(m, newdata = nd, reference = rf), "\n")
