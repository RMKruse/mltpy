#!/usr/bin/env Rscript
# fit_reference.R -- #225 R reference for the four nonzero-offset exponential
# interval designs (coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}).
#
# Reads the designs that export_designs.py wrote (data/*.f64, exact float64;
# data/*.csv for humans) and mltpy's side (data/mltpy_side.json), then:
#
#   A. Likelihood cross-check (fact 4): mlt's own loglik / scorei on the
#      unfitted ctm (offset passed to mlt()) at mltpy's check points, against
#      mltpy's NLL, gradient and score matrix, plus a hand-written pexp
#      likelihood as a third opinion.
#   B. Explicit-constraint reference (fact 2, ADR 0005 Decision 4 route):
#      alabama::auglag on mlt's loglik / score with hin = the n nonlinear
#      support rows theta_0 * exp(0.5 x_s gamma) + x_d beta + offset >= 0 and
#      the Bernstein monotonicity rows D theta_b >= 0 (with hin.jac), from the
#      mltpy package start, R's .mlt_start start, R's mlt() fit lifted onto
#      the support, perturbations of the package start and random feasible
#      starts (seed SEED).  KKT facts at every returned point.
#   C. R's own mlt() (fact 3), which has no support rule (ADR 0005 "What R
#      does"): default call, and from mltpy's package start.
#
# Run from the repo root:
#   Rscript research/degenerate-support-mle/r-reference/fit_reference.R
# Writes results.json next to this file.  Nothing in src/ or tests/ is used.

suppressPackageStartupMessages({
  library(mlt)
  library(basefun)
  library(survival)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", grep("^--file=", args_all, value = TRUE)[1])
if (is.na(file_arg) || file_arg == "")
  file_arg <- "research/degenerate-support-mle/r-reference/fit_reference.R"
here <- normalizePath(dirname(file_arg), mustWork = TRUE)
data_dir <- file.path(here, "data")

side <- fromJSON(file.path(data_dir, "mltpy_side.json"), simplifyVector = FALSE)

F_MLTPY   <- 1.609487056763   # mean NLL every mltpy solver reaches (#212)
SEED      <- 225L
TAUS      <- c(1e-10, 1e-8, 1e-6)  # activity thresholds on hin
BAND      <- 1e-7                  # mltpy's _EXPON_SUPPORT_TOL (feasible side)
CTRL_OUT  <- list(trace = FALSE, eps = 1e-12, itmax = 500L, method = "BFGS",
                  kkt2.check = TRUE)
CTRL_OPT  <- list(maxit = 5000L, reltol = 1e-15)

sha256 <- function(path) paste(as.character(unclass(openssl::sha256(file(path)))), collapse = "")

# Lawson-Hanson NNLS: min ||A x - b||_2 subject to x >= 0.
nnls_lh <- function(A, b, tol = 1e-13, maxit = 30L * ncol(A)) {
  n <- ncol(A)
  x <- numeric(n)
  P <- logical(n)
  ls_P <- function(P) {
    z <- numeric(n)
    cf <- qr.coef(qr(A[, P, drop = FALSE]), b)
    cf[is.na(cf)] <- 0
    z[P] <- cf
    z
  }
  w <- drop(crossprod(A, b - A %*% x))
  it <- 0L
  while (any(!P) && max(w[!P]) > tol && it < maxit) {
    it <- it + 1L
    j <- which(!P)[which.max(w[!P])]
    P[j] <- TRUE
    z <- ls_P(P)
    while (any(z[P] <= 0) && it < maxit) {
      it <- it + 1L
      Q <- P & z <= 0
      alpha <- min(x[Q] / (x[Q] - z[Q]))
      x <- x + alpha * (z - x)
      P <- P & x > tol
      z <- ls_P(P)
    }
    x <- z
    w <- drop(crossprod(A, b - A %*% x))
  }
  list(x = x, iterations = it, converged = it < maxit)
}

run_design <- function(D) {
  name <- D$name
  n <- D$n
  cols <- unlist(D$columns)
  f64 <- file.path(data_dir, D$f64)
  csvf <- file.path(data_dir, D$csv)
  stopifnot(sha256(f64) == D$f64_sha256, sha256(csvf) == D$csv_sha256)
  M <- matrix(readBin(f64, "double", n = n * length(cols), size = 8L,
                      endian = "little"), nrow = n)
  colnames(M) <- cols
  csv <- as.matrix(read.csv(csvf)[, cols])
  csv_vs_bin <- max(ifelse(is.infinite(M) & is.infinite(csv) &
                             sign(M) == sign(csv), 0, abs(csv - M)))
  lower <- M[, "lower"]
  upper <- M[, "upper"]
  xs <- M[, "xs"]
  off <- M[, "offset"]
  qd <- D$q_d
  xd <- if (qd > 0) M[, "xd"] else NULL
  sup <- unlist(D$support)
  p <- D$order + 1L
  k <- p + qd + 1L
  ig <- k
  ib <- if (qd > 0) p + 1L else integer(0)
  w <- rep(1, n)
  fin <- is.finite(upper)

  dat <- data.frame(y = Surv(lower, upper, type = "interval2"), xs = xs)
  if (qd > 0) dat$xd <- xd
  bas <- Bernstein_basis(numeric_var("y", support = sup, bounds = c(0, Inf)),
                         order = D$order, ui = "increasing")
  mod <- if (qd > 0) {
    ctm(bas, shifting = ~ xd, scaling = ~ xs, data = dat,
        todistr = "Exponential")
  } else {
    ctm(bas, scaling = ~ xs, data = dat, todistr = "Exponential")
  }
  cn <- c(sprintf("Bs%d(y)", seq_len(p)), if (qd > 0) "sft_xd", "scl_xs")
  stopifnot(identical(names(coef(mod)), cn))
  s <- mlt(mod, data = dat, offset = off, dofit = FALSE)

  ll_R  <- function(th) s$loglik(unname(th), weights = w)
  sci_R <- function(th) s$scorei(unname(th), weights = w)
  nll_R <- function(th) -ll_R(th)
  gnll_R <- function(th) -colSums(sci_R(th), na.rm = TRUE)

  # Hand-written likelihood with R's pexp semantics, written out from the
  # model (independent of mlt's internals).  The gradient keeps the
  # feasible-side lower weight for h_l >= -BAND (mltpy's convention at the
  # kink, ADR 0005 #164); mlt's own score uses dexp, i.e. 0 for h_l < 0.
  Bl <- model.matrix(bas, data = data.frame(y = lower))
  Bu <- matrix(0, n, p)
  Bu[fin, ] <- model.matrix(bas, data = data.frame(y = upper[fin]))
  parts <- function(th) {
    f  <- exp(0.5 * xs * th[ig])
    sh <- if (qd > 0) xd * th[ib] else 0
    h0l <- drop(Bl %*% th[1:p])
    h0u <- drop(Bu %*% th[1:p])
    list(f = f, sh = sh, h0l = h0l, h0u = h0u,
         hl = h0l * f + sh + off, hu = ifelse(fin, h0u * f + sh + off, Inf))
  }
  ll_hand_i <- function(th) {
    q <- parts(th)
    ifelse(fin, log(pexp(q$hu) - pexp(q$hl)),
           pexp(q$hl, lower.tail = FALSE, log.p = TRUE))
  }
  grad_ll_hand <- function(th, band = BAND) {
    q <- parts(th)
    Pi <- ifelse(fin, pexp(q$hu) - pexp(q$hl), NA)
    wl <- ifelse(q$hl >= -band, ifelse(fin, -exp(-q$hl) / Pi, -1), 0)
    wu <- ifelse(fin & q$hu >= 0, exp(-q$hu) / Pi, 0)
    g <- c(colSums((wl * Bl + wu * Bu) * q$f),
           if (qd > 0) sum((wl + wu) * xd),
           sum(0.5 * xs * q$f * (wl * q$h0l + wu * q$h0u)))
    g
  }

  # Constraint rows hin(theta) >= 0: the n support rows, then D theta_b.
  Dm <- cbind(diff(diag(p)), matrix(0, p - 1L, qd + 1L))
  hin <- function(th) {
    f <- exp(0.5 * xs * th[ig])
    c(th[1] * f + (if (qd > 0) xd * th[ib] else 0) + off, drop(Dm %*% th))
  }
  hin_jac <- function(th) {
    f <- exp(0.5 * xs * th[ig])
    J <- matrix(0, n, k)
    J[, 1] <- f
    if (qd > 0) J[, ib] <- xd
    J[, ig] <- 0.5 * th[1] * f * xs
    rbind(J, Dm)
  }
  num_jac <- function(fn, th, eps = 1e-6) {
    vapply(seq_along(th), function(j) {
      e <- replace(numeric(length(th)), j, eps)
      (fn(th + e) - fn(th - e)) / (2 * eps)
    }, numeric(length(fn(th))))
  }

  # ---- A. likelihood cross-check against mltpy (fact 4) -------------------
  xcheck <- lapply(D$check_points, function(cp) {
    th <- unlist(cp$theta)
    llR <- ll_R(th)
    llP <- -cp$nll
    gR <- colSums(sci_R(th), na.rm = TRUE)
    gP <- -unlist(cp$grad_nll)
    SR <- sci_R(th)
    SP <- do.call(rbind, lapply(cp$scorei, unlist))
    q <- parts(th)
    dS <- abs(SR - SP)
    rows_diff <- which(apply(dS, 1, max) > 1e-8)
    list(
      label = cp$label,
      min_support_slack = cp$min_support_slack,
      loglik_R = llR, loglik_mltpy = llP, loglik_hand = sum(ll_hand_i(th)),
      dloglik = llR - llP, rel_dloglik = (llR - llP) / abs(llR),
      max_abs_dgrad = max(abs(gR - gP)),
      max_abs_dgrad_hand_feasible_side = max(abs(grad_ll_hand(th) - gP)),
      max_abs_dscorei = max(dS),
      n_rows_score_diff_gt_1e8 = length(rows_diff),
      rows_score_diff_hl = q$hl[rows_diff],
      n_hl_neg = sum(q$hl < 0), n_hl_zero = sum(q$hl == 0),
      n_hl_neg_open = sum(q$hl < 0 & !fin),
      n_hu_nonpos = sum(fin & q$hu <= 0))
  })
  # The hand-written gradient equals mlt's score where every h_l > 0.
  th_chk <- unlist(D$check_points[[3]]$theta)  # feasible_1, slack > 0
  stopifnot(min(hin(th_chk)[1:n]) > 0,
            abs(sum(ll_hand_i(th_chk)) - ll_R(th_chk)) < 1e-9,
            max(abs(grad_ll_hand(th_chk) + gnll_R(th_chk))) < 1e-8,
            max(abs(hin_jac(th_chk) - num_jac(hin, th_chk))) < 1e-6)

  # ---- C. R's own mlt() (fact 3) ------------------------------------------
  fit_mlt <- function(theta = NULL) {
    warns <- character(0)
    t0 <- proc.time()[["elapsed"]]
    m <- withCallingHandlers(
      mlt(mod, data = dat, offset = off, theta = theta),
      warning = function(wn) {
        warns <<- c(warns, conditionMessage(wn))
        invokeRestart("muffleWarning")
      })
    el <- proc.time()[["elapsed"]] - t0
    cf <- coef(m)
    q <- parts(cf)
    g <- hin(cf)
    list(theta_start = unname(m$theta), coef = unname(cf),
         logLik = as.numeric(logLik(m)), F = -as.numeric(logLik(m)) / n,
         convergence = m$convergence, warnings = unique(warns),
         n_support_rows_negative = sum(g[1:n] < 0),
         n_support_rows_below_minus_1e7 = sum(g[1:n] < -1e-7),
         min_support_row = min(g[1:n]), max_support_row = max(g[1:n]),
         n_lowest_bin_hl_negative = sum(q$hl < 0 & lower == 0),
         n_open_rows_hl_negative = sum(q$hl < 0 & !fin),
         min_monotonicity_row = min(g[n + seq_len(p - 1L)]),
         elapsed_s = el)
  }
  mlt_default <- fit_mlt()
  mlt_from_pkg <- fit_mlt(theta = unlist(D$package_start))

  # ---- B. explicit-constraint auglag (fact 2) -----------------------------
  lift <- function(th, margin) {
    # Parallel shift of theta_b so min support slack equals `margin`
    # (beta, gamma and the theta_b spacing unchanged).
    f <- exp(0.5 * xs * th[ig])
    need <- max((-(if (qd > 0) xd * th[ib] else 0) - off) / f)
    th[1:p] <- th[1:p] + (need + margin - th[1])
    th
  }
  set.seed(SEED + 1000L * (qd > 0) + 100L * (off[1] > 0))
  pkg <- unlist(D$package_start)
  r_start <- unname(mlt_default$theta_start)
  starts <- list(
    list(label = "mltpy_package_start", theta = pkg),
    list(label = "R_mlt_start (raw .mlt_start)", theta = r_start))
  if (min(hin(r_start)) <= 0)
    starts <- c(starts, list(list(
      label = "R_mlt_start sorted+lifted (slack 0.01)",
      theta = lift(c(sort(r_start[1:p]), r_start[-(1:p)]), 0.01))))
  starts <- c(starts, list(list(
    label = "R_mlt_fit lifted (slack 1e-3)",
    theta = lift(c(cummax(mlt_default$coef[1:p]), mlt_default$coef[-(1:p)]),
                 1e-3))))
  for (j in seq_along(c(0.1, 0.1, 1, 1))) {
    rad <- c(0.1, 0.1, 1, 1)[j]
    th <- pkg + rad * rnorm(k)
    th[1:p] <- sort(th[1:p])
    starts <- c(starts, list(list(
      label = sprintf("package_start + N(0, %g^2), sorted+lifted", rad),
      theta = lift(th, runif(1, 0.01, 0.5)))))
  }
  for (j in 1:8) {
    beta <- if (qd > 0) runif(1, -2, 2) else numeric(0)
    gamma <- runif(1, -1.5, 1.5)
    th <- c(cumsum(c(0, rexp(p - 1L, 1 / 0.6))), beta, gamma)
    starts <- c(starts, list(list(
      label = sprintf("random feasible %d", j),
      theta = lift(th, runif(1, 0.01, 1)))))
  }

  kkt_facts <- function(th, lam_auglag) {
    gF <- -grad_ll_hand(th)      # feasible-side gradient of the total NLL
    gM <- gnll_R(th)             # mlt's score
    hv <- hin(th)
    J <- hin_jac(th)
    by_tau <- lapply(TAUS, function(tau) {
      act <- which(hv <= tau)
      if (length(act) == 0) {
        return(list(tau = tau, n_active = 0L, n_active_support = 0L,
                    rank = 0L, stationarity_nnls = max(abs(gF)),
                    stationarity_nnls_mlt_score = max(abs(gM))))
      }
      JA <- J[act, , drop = FALSE]
      nn <- nnls_lh(t(JA), gF)
      nnM <- nnls_lh(t(JA), gM)
      sv <- svd(JA)$d
      list(tau = tau, n_active = length(act),
           n_active_support = sum(act <= n),
           active_monotonicity = act[act > n] - n,
           rank = sum(sv > max(dim(JA)) * .Machine$double.eps * sv[1]),
           stationarity_nnls = max(abs(gF - drop(crossprod(JA, nn$x)))),
           stationarity_nnls_mlt_score =
             max(abs(gM - drop(crossprod(JA, nnM$x)))),
           nnls_converged = nn$converged,
           n_lambda_positive = sum(nn$x > 1e-8),
           sum_lambda = sum(nn$x))
    })
    list(grad_nll_feasible_side = gF, grad_nll_mlt_score = gM,
         stationarity_auglag_lambda =
           max(abs(gF - drop(crossprod(J, lam_auglag)))),
         max_complementarity_auglag = max(abs(lam_auglag * hv)),
         by_tau = by_tau)
  }

  fits <- lapply(starts, function(st) {
    th0 <- st$theta
    rec <- list(label = st$label, start = th0,
                start_min_support_slack = min(hin(th0)[1:n]),
                start_min_monotonicity = min(hin(th0)[n + seq_len(p - 1L)]),
                start_F = nll_R(th0) / n)
    t0 <- proc.time()[["elapsed"]]
    a <- tryCatch(suppressWarnings(alabama::auglag(
      par = th0, fn = nll_R, gr = gnll_R, hin = hin, hin.jac = hin_jac,
      control.outer = CTRL_OUT, control.optim = CTRL_OPT)),
      error = function(e) e)
    rec$elapsed_s <- proc.time()[["elapsed"]] - t0
    if (inherits(a, "error")) {
      rec$error <- conditionMessage(a)
      return(rec)
    }
    th <- a$par
    hv <- hin(th)
    q <- parts(th)
    rec$theta <- th
    rec$theta_b <- th[1:p]
    rec$beta <- if (qd > 0) th[ib] else NULL
    rec$gamma <- th[ig]
    rec$logLik <- ll_R(th)
    rec$F <- -rec$logLik / n
    rec$F_minus_F_mltpy <- rec$F - F_MLTPY
    rec$F_minus_F_mltpy_fit <- rec$F - D$mltpy_fit$F
    rec$max_support_violation <- max(0, -hv[1:n])
    rec$max_monotonicity_violation <- max(0, -hv[n + seq_len(p - 1L)])
    rec$min_support_slack <- min(hv[1:n])
    rec$max_support_slack <- max(hv[1:n])
    rec$theta0_plus_offset <- th[1] + off[1]
    rec$max_abs_dtheta_vs_mltpy_fit <- max(abs(th - unlist(D$mltpy_fit$theta)))
    rec$convergence <- a$convergence
    rec$message <- if (is.null(a$message)) NA else a$message
    rec$outer_iterations <- a$outer.iterations
    rec$counts <- unname(a$counts)
    rec$kkt1 <- a$kkt1
    rec$kkt2 <- a$kkt2
    rec$max_abs_auglag_gradient <- max(abs(a$gradient))
    rec$lambda_support_sum <- sum(a$lambda[1:n])
    rec$lambda_monotonicity <- a$lambda[n + seq_len(p - 1L)]
    rec$n_lambda_support_positive <- sum(a$lambda[1:n] > 1e-8)
    rec$sigma <- a$sigma
    rec$kkt <- kkt_facts(th, a$lambda)
    rec
  })

  Fs <- vapply(fits, function(r) if (is.null(r$F)) NA_real_ else r$F,
               numeric(1))
  viol <- vapply(fits, function(r)
    if (is.null(r$F)) NA_real_
    else max(r$max_support_violation, r$max_monotonicity_violation),
    numeric(1))
  best <- which.min(ifelse(viol <= 1e-7, Fs, NA))

  # Fact 4 at the exact vertex theta_0 = -offset, beta = gamma = 0, with
  # mltpy's fitted increments.
  thm <- unlist(D$mltpy_fit$theta)
  vtx <- thm
  vtx[1:p] <- thm[1:p] - thm[1] - off[1]
  if (qd > 0) vtx[ib] <- 0
  vtx[ig] <- 0
  vertex <- list(theta = vtx, loglik_R = ll_R(vtx), F_R = nll_R(vtx) / n,
                 loglik_hand = sum(ll_hand_i(vtx)),
                 min_support_row = min(hin(vtx)[1:n]),
                 max_support_row = max(hin(vtx)[1:n]))

  # ---- D. the face theta_0 = -offset, beta = gamma = 0 --------------------
  # On that face h(y|x) = h_0(y) + offset, i.e. the unscaled, shift-free ctm
  # with Bs1(y) fixed at -offset (cf. the #160 cross-check with
  # mlt(fixed = c("Bs1(y)" = 0))).  Every support row is exactly 0 there.
  # D1: R's own mlt(fixed =) on that ctm (default and tight optimiser
  #     tolerances), started from the package start's spacing (mlt's own
  #     .mlt_start ignores the offset once a coefficient is fixed, and its
  #     start has -Inf loglik here).
  # D2: Newton polish on the face in the null space of the monotonicity rows
  #     that D1 leaves active (slack < 1e-6), with mlt's score and a
  #     numDeriv Hessian of it; multipliers of the active rows by least
  #     squares.
  mod0 <- ctm(bas, todistr = "Exponential")
  dat0 <- data.frame(y = dat$y)
  fx <- c("Bs1(y)" = -off[1])
  st_face <- (pkg[1:p] - pkg[1] - off[1])[-1]
  face_fit <- function(optim) {
    warns <- character(0)
    m0 <- withCallingHandlers(
      mlt(mod0, data = dat0, offset = off, fixed = fx, theta = st_face,
          optim = optim),
      warning = function(wn) {
        warns <<- c(warns, conditionMessage(wn))
        invokeRestart("muffleWarning")
      })
    th <- c(unname(coef(m0)), if (qd > 0) 0, 0)
    list(m = m0, theta = th, warns = unique(warns))
  }
  fd <- face_fit(mltoptim())
  ft <- face_fit(mltoptim(auglag = list(maxtry = 5, kkt2.check = FALSE,
                                        eps = 1e-12, itmax = 1000L,
                                        method = "BFGS"),
                          abstol = 1e-12, reltol = 1e-14))
  th1 <- if (nll_R(ft$theta) <= nll_R(fd$theta)) ft$theta else fd$theta
  Dp <- diff(diag(p))
  act_m <- which(drop(Dp %*% th1[1:p]) < 1e-6)
  A_eq <- rbind(c(1, numeric(p - 1L)), Dp[act_m, , drop = FALSE])
  Z <- MASS::Null(t(A_eq))                 # p x (p - 1 - |act_m|)
  thb_of <- function(z) th1[1:p] + drop(Z %*% z)
  full_of <- function(z) c(thb_of(z), if (qd > 0) 0, 0)
  # A_eq th1 is held exactly: theta_0 stays -offset, active rows stay equal.
  th1[1:p] <- th1[1:p] - th1[1] - off[1]
  for (r in act_m) th1[r + 1L] <- th1[r]
  gz <- function(z) drop(crossprod(Z, gnll_R(full_of(z))[1:p]))
  z <- numeric(ncol(Z))
  newton <- list()
  for (it in 1:50) {
    g <- gz(z)
    newton[[it]] <- max(abs(g))
    if (max(abs(g)) < 1e-11) break
    H <- numDeriv::jacobian(gz, z)
    H <- (H + t(H)) / 2
    z <- z - solve(H, g)
  }
  thf <- full_of(z)
  gb <- gnll_R(thf)[1:p]
  mu <- qr.coef(qr(t(A_eq)), gb)
  Hz <- numDeriv::jacobian(gz, z)
  face <- list(
    mlt_default = list(theta = fd$theta, logLik = as.numeric(logLik(fd$m)),
                       F = nll_R(fd$theta) / n,
                       convergence = fd$m$convergence, warnings = fd$warns),
    mlt_tight = list(theta = ft$theta, logLik = as.numeric(logLik(ft$m)),
                     F = nll_R(ft$theta) / n,
                     convergence = ft$m$convergence, warnings = ft$warns),
    active_monotonicity_rows = act_m,
    newton_max_abs_reduced_grad = unlist(newton),
    reduced_hessian_eigen = eigen((Hz + t(Hz)) / 2, only.values = TRUE)$values,
    theta = thf, logLik = ll_R(thf), F = nll_R(thf) / n,
    F_minus_F_mltpy = nll_R(thf) / n - F_MLTPY,
    F_minus_F_mltpy_fit = nll_R(thf) / n - D$mltpy_fit$F,
    max_abs_dtheta_vs_mltpy_fit = max(abs(thf - thm)),
    multiplier_theta0_pin = mu[1],
    multipliers_active_monotonicity = mu[-1],
    face_stationarity = max(abs(gb - drop(crossprod(A_eq, mu)))),
    min_inactive_monotonicity_slack =
      if (length(act_m) < p - 1L) min(drop(Dp %*% thf[1:p])[-act_m]) else NA,
    support_rows_exactly_zero = sum(hin(thf)[1:n] == 0),
    lowest_bin_hl_exactly_zero = sum(parts(thf)$hl == 0 & lower == 0),
    kkt = kkt_facts(thf, numeric(n + p - 1L)))

  # ---- E. local feasible probe around the face optimum --------------------
  # Random directions of fixed length r, theta_b sorted (monotonicity), then
  # theta_b lifted in parallel to a support slack of 0 (half the draws) or
  # U(0, r).  dF is on the total-NLL scale.
  set.seed(SEED + 7L)
  F_c <- nll_R(thf)
  probe <- lapply(c(1e-6, 1e-4, 1e-2, 1e-1), function(r) {
    dF <- vapply(seq_len(2000L), function(j) {
      d <- rnorm(k)
      th <- thf + r * d / sqrt(sum(d^2))
      th[1:p] <- sort(th[1:p])
      th <- lift(th, if (j %% 2L == 0L) 0 else runif(1, 0, r))
      stopifnot(min(hin(th)) >= -1e-15)
      nll_R(th) - F_c
    }, numeric(1))
    list(radius = r, n_draws = length(dF), min_dF_total = min(dF),
         n_dF_negative = sum(dF < 0), n_dF_below_minus_1e12 = sum(dF < -1e-12),
         median_dF_total = median(dF))
  })

  list(
    name = name, n = n, p = p, q_d = qd, support = sup,
    coef_names = cn, offset = off[1],
    data = list(f64_sha256 = D$f64_sha256, csv_sha256 = D$csv_sha256,
                max_abs_csv_minus_f64 = csv_vs_bin,
                n_lowest_bin = sum(lower == 0), n_open = sum(!fin)),
    seed_starts = SEED + 1000L * (qd > 0) + 100L * (off[1] > 0),
    seed_probe = SEED + 7L,
    likelihood_crosscheck = xcheck,
    vertex = vertex,
    face = face,
    local_probe = probe,
    mltpy_fit = list(theta = thm, F = D$mltpy_fit$F,
                     verdict = D$mltpy_fit$verdict),
    auglag = fits,
    auglag_summary = list(
      n_starts = length(fits),
      n_error = sum(is.na(Fs)),
      convergence_codes = vapply(fits, function(r)
        if (is.null(r$convergence)) NA_integer_ else as.integer(r$convergence),
        integer(1)),
      F = Fs, max_violation = viol,
      best_feasible_label = if (length(best)) fits[[best]]$label else NA,
      best_feasible_F = if (length(best)) Fs[best] else NA,
      min_F_minus_F_mltpy_feasible_1e7 =
        if (length(best)) Fs[best] - F_MLTPY else NA,
      n_feasible_1e7_below_F_mltpy_by_1e9 =
        sum(viol <= 1e-7 & Fs < F_MLTPY - 1e-9, na.rm = TRUE)),
    mlt_default = mlt_default,
    mlt_from_package_start = mlt_from_pkg)
}

t_all <- proc.time()[["elapsed"]]
results <- lapply(side$designs, function(D) {
  cat("design", D$name, "...\n")
  r <- run_design(D)
  s <- r$auglag_summary
  cat(sprintf("  auglag: %d starts, codes {%s}, best feasible F %.12f (%s)\n",
              s$n_starts, paste(s$convergence_codes, collapse = ","),
              s$best_feasible_F, s$best_feasible_label))
  cat(sprintf("  mlt(): logLik %.6f F %.6f conv %d, %d/%d support rows < 0\n",
              r$mlt_default$logLik, r$mlt_default$F,
              r$mlt_default$convergence,
              r$mlt_default$n_support_rows_negative, r$n))
  x <- r$likelihood_crosscheck[[1]]
  cat(sprintf("  xcheck at mltpy fit: dll %.2e, max|dgrad| %.2e\n",
              x$dloglik, x$max_abs_dgrad))
  r
})

git_head <- tryCatch(system2("git", c("-C", here, "rev-parse", "HEAD"),
                             stdout = TRUE), error = function(e) NA)
pk <- c("mlt", "tram", "basefun", "variables", "alabama", "survival",
        "jsonlite", "numDeriv", "openssl")
out <- list(
  provenance = list(
    git_head = git_head,
    mltpy_side_git_head = side$provenance$git_head,
    mltpy_library_source_sha256 = side$provenance$library_source_sha256,
    design_data_sha256_remeasure_convention =
      side$provenance$design_data_sha256_remeasure_convention,
    mltpy_side_json_sha256 = sha256(file.path(data_dir, "mltpy_side.json")),
    R = R.version.string,
    platform = R.version$platform,
    packages = setNames(lapply(pk, function(x)
      as.character(packageVersion(x))), pk),
    seed = SEED, activity_thresholds = TAUS, feasible_side_band = BAND,
    auglag_control_outer = CTRL_OUT, auglag_control_optim = CTRL_OPT,
    F_mltpy = F_MLTPY,
    elapsed_s = proc.time()[["elapsed"]] - t_all),
  designs = results)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, na = "string",
                  pretty = TRUE, null = "null"),
           file.path(here, "results.json"))
cat("wrote", file.path(here, "results.json"), "\n")
