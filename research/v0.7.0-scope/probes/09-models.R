# Shared by the 09 probes: one corpus file -> R model and data, and the
# coefficient maps. R orders vec_F(Theta), mltpy vec_C(Theta); shift and
# scaling coefficients keep their order and sign (plain ctm).
suppressMessages({library(mlt); library(survival); library(jsonlite); library(sandwich)})
dists <- c(normal = "Normal", logistic = "Logistic", min_extreme_value = "MinExtrVal",
           laplace = "Laplace", cauchy = "Cauchy")

build <- function(s) {
  n <- length(s$y)
  d <- data.frame(row = seq_len(n))
  yv <- numeric_var("y", support = s$y_support, bounds = c(-Inf, Inf))
  d$y <- if (s$cens == "none") s$y else if (s$cens == "interval")
    R(cleft = s$y, cright = s$y_upper) else if (is.null(s$trunc_lower))
      Surv(s$y, s$event == 1) else Surv(s$trunc_lower, s$y, s$event == 1)
  By <- Bernstein_basis(yv, order = s$order_y, ui = "increasing")
  Bx <- sh <- sc <- NULL
  if (identical(s$xbasis, "bernstein")) {
    d$x <- s$x
    Bx <- Bernstein_basis(numeric_var("x", support = s$x_support), order = s$order_x)
  } else if (identical(s$xbasis, "onehot")) {
    d$x <- factor(s$x, levels = 0:(s$K - 1))
    Bx <- as.basis(~ x - 1, data = d)
  }
  lin <- function(M, stem) {
    nm <- paste0(stem, seq_len(ncol(M)))
    d[nm] <<- as.data.frame(M)
    as.basis(as.formula(paste("~", paste(nm, collapse = "+"))), data = d, remove_intercept = TRUE)
  }
  if (!is.null(s$X)) sh <- lin(as.matrix(s$X), "X")
  if (!is.null(s$Z)) sc <- lin(as.matrix(s$Z), "Z")
  m <- ctm(response = By, interacting = Bx, shifting = sh, scaling = sc,
           todistr = dists[[s$dist]])
  list(m = m, d = d)
}

# R's theta -> mltpy's layout: vec_F(Theta) to vec_C(Theta), the rest as is.
to_py <- function(th, s) {
  if (is.null(s$xbasis)) return(unname(th))
  p <- s$order_y + 1; q <- if (s$xbasis == "onehot") s$K else s$order_x + 1
  c(as.vector(t(matrix(th[seq_len(p * q)], p, q))), unname(th[-seq_len(p * q)]))
}

to_r <- function(th, s) {
  if (is.null(s$xbasis)) return(th)
  p <- s$order_y + 1; q <- if (s$xbasis == "onehot") s$K else s$order_x + 1
  c(as.vector(matrix(th[seq_len(p * q)], p, q, byrow = TRUE)), th[-seq_len(p * q)])
}
