suppressPackageStartupMessages(library(mlt))
args <- commandArgs(TRUE); S <- args[1]
D <- as.matrix(read.table(file.path(S, "exp_data.txt")))
d <- data.frame(y = D[,1], x1 = D[,2], x2 = D[,3], xs = D[,4])
J <- jsonlite::fromJSON(file.path(S, "py_exp.json"))
n <- nrow(d); off <- rep(0.2, n)
yv <- numeric_var("y", support = c(0, max(d$y) * 1.01))
B <- Bernstein_basis(yv, order = 6, ui = "increasing")
for (sc in c(FALSE, TRUE)) {
  cat("\n==== scaled =", sc, "\n")
  m <- if (sc) ctm(B, shifting = ~ x1 + x2, scaling = ~ xs, todistr = "Exponential", data = d) else
               ctm(B, shifting = ~ x1 + x2, todistr = "Exponential", data = d)
  th <- J[[if (sc) "exp_scaled_auglag" else "exp_unscaled_auglag"]]$theta
  p <- 7; thR <- th; thR[p + 1:2] <- -th[p + 1:2]   # beta sign flip
  f0 <- mlt(m, data = d, offset = off, theta = setNames(thR, c(paste0("Bs", 1:7, "(y)"), "x1", "x2", if (sc) "xs")), dofit = FALSE)
  cf <- coef(f0); cat("R coef names:", names(cf), "\n")

  cat("R logLik at mltpy theta:", logLik(f0), "\n")
  H <- Hessian(f0); cat("eig H (R, at mltpy theta):", signif(eigen(H, symmetric=TRUE)$values, 4), "\n")
  r <- try(vcov(f0)); if (!inherits(r, "try-error")) cat("R vcov diag:", signif(diag(r), 6), "\n")
  fit <- try(mlt(m, data = d, offset = off))
  if (!inherits(fit, "try-error")) {
    cat("R fit coef:", signif(coef(fit), 5), "\n R logLik:", logLik(fit), " conv:", fit$convergence, "\n")
    r2 <- try(vcov(fit)); if (!inherits(r2, "try-error")) cat("R fit vcov diag:", signif(diag(r2), 6), "\n")
    try(cat("eig H (R fit):", signif(eigen(Hessian(fit), symmetric=TRUE)$values, 4), "\n"))
  }
}
