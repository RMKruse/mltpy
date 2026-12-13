# Hyman spline and qmlt inversion references (issue #303)
#
# R's qmlt() inverts the CDF grid through mlt:::.invf, which calls
#   s <- spline(x = qq, y = pr, method = "hyman")
#   approx(x = s$y, y = s$x, xout = p, yleft = -Inf, yright = Inf)
# This script writes references for mltpy's port of both steps
# (mltpy._spline) and for right-censored quantile prediction at R's
# coefficients.
#
# Run from the repository root:  Rscript reference/generate_hyman_reference.R
# Last run with R 4.6.1, mlt 1.8-4, tram 1.4-7.
#
# Writes to reference/:
#
#   hyman_<case>_{x,y,xout,yout}.txt
#       spline(x, y, method = "hyman") with its default n = 3·(regularised
#       points) and xmin, xmax: the input x, y and R's output x, y.  Cases:
#         inc2, inc3, inc4  — increasing data with 2, 3 and 4 points
#         inc50             — 50 increasing points on an uneven grid, with
#                             at least one FMM slope clamped by hyman_filter
#         flat              — a flat run inside increasing data
#         ties              — unsorted x with tied values (merged by mean)
#         decreasing        — a decreasing series
#
#   approx_ties_{x,y,xout,yout}.txt
#       approx(x, y, xout, yleft = -Inf, yright = Inf) on x with ties
#       (merged by the mean of y), xout including both ends and points
#       outside the range.
#
#   hyman_qmlt_<m>_{y,event,x,support,theta,newdata_x,q,prob,quantile}.txt
#       for <m> in {coxph, coxph_steep, survreg}: the data, "a b",
#       coef(as.mlt(fit)), the newdata x, mkgrid(fit, n = 50), the
#       probabilities and predict(type = "quantile"), one row per newdata
#       row, row-major.
#         coxph       — tram::Coxph(time ~ x, order = 6), support (0.9·min y,
#                       1.1·max y), with grid points in (0, a);
#         coxph_steep — tram::Coxph(time ~ x, order = 6), support (0.5,
#                       max y), p 0.01 to 0.95 at x = −1, 0, 1 (the setting
#                       #303 measured), on narrow-spread times: the CDF
#                       rises over a few grid points, where hyman_filter
#                       clamps.  SciPy's not-a-knot spline, used before
#                       #303, misses R here by up to 1.3e-2 (0.22%);
#         survreg     — tram::Survreg(time ~ x, order = 1,
#                       dist = "weibull").

suppressPackageStartupMessages({
  library(mlt)
  library(tram)
  library(survival)
})

out_dir <- "reference"
stopifnot(dir.exists(out_dir))

.num <- function(v) sprintf("%.17g", v)
.write <- function(v, name) writeLines(.num(v), con = file.path(out_dir, name))

# ---- spline(method = "hyman") ----------------------------------------------

.write_spline <- function(tag, x, y, clamped = FALSE) {
  s <- suppressWarnings(spline(x, y, method = "hyman"))
  if (clamped) {
    # hyman_filter must have moved at least one FMM slope.
    r <- suppressWarnings(stats:::regularize.values(x, y, mean))
    fmm <- environment(splinefun(r$x, r$y, method = "fmm"))$z$b
    hym <- environment(splinefun(r$x, r$y, method = "hyman"))$z$b
    stopifnot(any(abs(fmm - hym) > 1e-6))
  }
  .write(x, sprintf("hyman_%s_x.txt", tag))
  .write(y, sprintf("hyman_%s_y.txt", tag))
  .write(s$x, sprintf("hyman_%s_xout.txt", tag))
  .write(s$y, sprintf("hyman_%s_yout.txt", tag))
  cat(sprintf("hyman %s: %d points in, %d out\n", tag, length(x),
              length(s$x)))
}

.write_spline("inc2", c(0.5, 2), c(0.2, 0.9))
.write_spline("inc3", c(0, 1, 3), c(0, 0.3, 1))
.write_spline("inc4", c(0, 0.5, 2, 3), c(0.1, 0.15, 0.7, 0.75))

x50 <- (1:50)^1.3 / 10
y50 <- pnorm(x50 - 3) + 0.2 * (x50 > 4)
.write_spline("inc50", x50, y50, clamped = TRUE)

.write_spline("flat", 1:8, c(0, 0.1, 0.3, 0.3, 0.3, 0.6, 0.9, 1))
.write_spline("ties", c(2, 1, 0, 1, 3, 4, 3), c(0.5, 0.2, 0, 0.4, 0.7, 1, 0.9))
.write_spline("decreasing", 0:9, exp(-(0:9) / 3))

# ---- approx with tied x ----------------------------------------------------

x_ap <- c(0, 0.2, 0.2, 0.5, 0.8, 0.8, 0.8, 1)
y_ap <- c(0, 1, 2, 3, 4, 5, 6, 7)
xout_ap <- c(-0.1, 0, 0.1, 0.2, 0.35, 0.5, 0.8, 0.9, 1, 1.1)
ap <- suppressWarnings(approx(x_ap, y_ap, xout = xout_ap,
                              yleft = -Inf, yright = Inf))
.write(x_ap, "approx_ties_x.txt")
.write(y_ap, "approx_ties_y.txt")
.write(xout_ap, "approx_ties_xout.txt")
.write(ap$y, "approx_ties_yout.txt")

# ---- right-censored qmlt at R's coefficients -------------------------------

prob_all <- c(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
nd_all <- c(-1.5, -1, 0, 1)

.write_qmlt <- function(tag, fit, y, event, x, a, b, prob = prob_all,
                        nd_x = nd_all) {
  .path <- function(what) sprintf("hyman_qmlt_%s_%s.txt", tag, what)
  q <- mkgrid(as.mlt(fit), n = 50)[[1]]
  stopifnot(length(q) == 50L, q[1] == 0, abs(q[50] - b) < 1e-12 * b)
  nd <- data.frame(x = nd_x)
  quant <- predict(as.mlt(fit), newdata = nd, prob = prob, type = "quantile")
  stopifnot(is.matrix(quant), is.numeric(quant),
            dim(quant) == c(length(prob), length(nd_x)),
            all(quant > 0 & quant < b))
  .write(y, .path("y"))
  writeLines(as.character(event), con = file.path(out_dir, .path("event")))
  .write(x, .path("x"))
  writeLines(paste(.num(a), .num(b)), con = file.path(out_dir, .path("support")))
  .write(coef(as.mlt(fit)), .path("theta"))
  .write(nd_x, .path("newdata_x"))
  .write(q, .path("q"))
  .write(prob, .path("prob"))
  .write(as.vector(quant), .path("quantile"))  # column-major = row per nd
  cat(sprintf("qmlt %s: n=%d, events=%d, %d grid points in (0, a)\n", tag,
              length(y), sum(event), sum(q > 0 & q < a)))
}

set.seed(303)
n_cx <- 200
x_cx <- rnorm(n_cx)
t_cx <- exp(2 + 0.3 * x_cx + 0.12 * log(rexp(n_cx)))
c_cx <- runif(n_cx, 9, 30)
y_cx <- pmin(t_cx, c_cx)
event_cx <- as.integer(t_cx <= c_cx)
a_cx <- min(y_cx) * 0.9
b_cx <- max(y_cx) * 1.1
df_cx <- data.frame(x = x_cx)
df_cx$time <- Surv(y_cx, event_cx)
fit_cx <- tram::Coxph(time ~ x, data = df_cx, support = c(a_cx, b_cx),
                      order = 6)
.write_qmlt("coxph", fit_cx, y_cx, event_cx, x_cx, a_cx, b_cx)

set.seed(3031)
n_sv <- 200
x_sv <- rnorm(n_sv)
t_sv <- exp(2 + 0.3 * x_sv + 0.25 * log(rexp(n_sv)))
c_sv <- runif(n_sv, 8, 40)
y_sv <- pmin(t_sv, c_sv)
event_sv <- as.integer(t_sv <= c_sv)
a_sv <- min(y_sv) * 0.9
b_sv <- max(y_sv) * 1.1
df_sv <- data.frame(x = x_sv)
df_sv$time <- Surv(y_sv, event_sv)
fit_sv <- tram::Survreg(time ~ x, data = df_sv, support = c(a_sv, b_sv),
                        order = 1, dist = "weibull")
.write_qmlt("survreg", fit_sv, y_sv, event_sv, x_sv, a_sv, b_sv)

set.seed(307)
n_st <- 200
x_st <- rnorm(n_st)
t_st <- exp(2 + 0.3 * x_st + 0.06 * log(rexp(n_st)))
c_st <- runif(n_st, 9, 30)
y_st <- pmin(t_st, c_st)
event_st <- as.integer(t_st <= c_st)
a_st <- 0.5
b_st <- max(y_st)
df_st <- data.frame(x = x_st)
df_st$time <- Surv(y_st, event_st)
fit_st <- tram::Coxph(time ~ x, data = df_st, support = c(a_st, b_st),
                      order = 6)
.write_qmlt("coxph_steep", fit_st, y_st, event_st, x_st, a_st, b_st,
            prob = c(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
            nd_x = c(-1, 0, 1))
