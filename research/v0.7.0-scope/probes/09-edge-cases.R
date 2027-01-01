# Small behaviour probes, run under both libraries.
#   [R_LIBS=...] Rscript 09-edge-cases.R
suppressMessages({library(mlt); library(tram)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "basefun", as.character(packageVersion("basefun")), "\n")
show <- function(tag, e) { r <- tryCatch(withCallingHandlers(e, warning = function(w) { cat("  warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") }),
  error = function(e) paste("ERROR:", conditionMessage(e))); cat(tag, ":", format(r, digits = 6), "\n") }
set.seed(1)
d <- data.frame(x = rnorm(100)); d$y <- cut(d$x + rlogis(100), c(-Inf, -1, 1, Inf), ordered_result = TRUE)
m <- Polr(y ~ x, data = d)
nd <- d[1:4, ]; nd$y[2] <- NA
show("1. ordered response, NA in newdata, type trafo", predict(as.mlt(m), newdata = nd, type = "trafo"))
show("1b. same, type distribution", predict(as.mlt(m), newdata = nd, type = "distribution"))
nx <- d[1:4, ]; nx$x[2] <- NA
show("1c. NA in the covariate of newdata", predict(as.mlt(m), newdata = nx, type = "trafo"))
dc <- data.frame(y = rnorm(50, 5), x = rnorm(50)); b1 <- as.mlt(BoxCox(y ~ x, data = dc))
nc <- dc[1:4, ]; nc$y[2] <- NA
show("2. continuous response, NA in newdata", predict(b1, newdata = nc, type = "trafo"))
nc <- dc[1:4, ]; nc$x[2] <- NA
show("2b. continuous response, NA covariate", predict(b1, newdata = nc, type = "trafo"))
dn <- dc; dn$x[3] <- NA
show("3. fit with an NA covariate (plain mlt)", { By <- Bernstein_basis(numeric_var("y", support = range(dc$y)), order = 4, ui = "increasing")
  c(logLik(mlt(ctm(By, shifting = ~ x, data = dn), data = dn))) })
yn <- dc; yn$y[3] <- NA
show("3b. fit with an NA response (plain mlt)", c(logLik(mlt(ctm(By, shifting = ~ x, data = dc), data = yn))))
if ("TOTP" %in% names(formals(mltoptim))) {
  By <- Bernstein_basis(numeric_var("y", support = range(dc$y)), order = 4, ui = "increasing")
  one <- mltoptim(TOTP = TRUE)["activeset_nlminb"]
  bad <- mltoptim(activeset_nlminb = list(control = list(iter.max = 1L, eps.tol = 1e-8), nlminb = list(iter.max = 1L, eval.max = 1L)), TOTP = TRUE)
  att <- attributes(bad); bad <- bad["activeset_nlminb"]; attr(bad, "TOTP") <- TRUE; attr(bad, "verbose") <- FALSE
  show("4. TOTP where every optimiser fails", { f <- mlt(ctm(By), data = dc, optim = bad); c(convergence = f$convergence, coef = coef(f)) })
}
