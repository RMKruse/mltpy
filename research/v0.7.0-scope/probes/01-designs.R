# Shared designs for the 01-* probes. Exact data unless a name says otherwise.
# bs⊗bs, onehot⊗bs (strata), each unscaled and scaled. set.seed per design.
suppressPackageStartupMessages({library(tram); library(mlt); library(survival)})

set.seed(1)
n <- 300L
x  <- runif(n)
s  <- factor(sample(c("a", "b", "c"), n, TRUE))
z  <- rnorm(n)
x1 <- rnorm(n)
y  <- 0.5 + x + 0.4 * (s == "b") + rnorm(n, sd = 0.6 * exp(0.15 * z))
d  <- data.frame(y = y, x = x, s = s, z = z, x1 = x1)
sup <- c(min(y) - 0.2, max(y) + 0.2)

By <- function(order = 3L)
  Bernstein_basis(numeric_var("y", support = sup), order = order, ui = "increasing")
Bx <- Bernstein_basis(numeric_var("x", support = c(0, 1)), order = 1L, ui = "none")
Bs <- as.basis(~ s - 1, data = d)                      # one-hot
Bz <- as.basis(~ z, data = d, remove_intercept = TRUE)

fit <- function(..., data = d) suppressWarnings(mlt(ctm(...), data = data))
bsbs   <- fit(By(), interacting = Bx, todistr = "Normal")
ohbs   <- fit(By(), interacting = Bs, todistr = "Normal")
bsbs_z <- fit(By(), interacting = Bx, scaling = Bz, todistr = "Normal")
ohbs_z <- fit(By(), interacting = Bs, scaling = Bz, todistr = "Normal")

try_ <- function(label, expr) {
  w <- character()
  r <- withCallingHandlers(tryCatch(expr, error = function(e) e),
    warning = function(m) { w <<- c(w, conditionMessage(m)); invokeRestart("muffleWarning") })
  st <- if (inherits(r, "error")) paste("ERROR:", gsub("\\s+", " ", conditionMessage(r))) else "ok"
  cat(sprintf("%-46s %s", label, st))
  if (length(w)) cat("  [warn:", paste(unique(gsub("\\s+", " ", w)), collapse = " | "), "]")
  cat("\n")
  invisible(if (inherits(r, "error")) NULL else r)
}
