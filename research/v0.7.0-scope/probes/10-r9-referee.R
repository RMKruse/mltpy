# R9 referee: R's own logLik at mltpy's coefficients, and R's own score there.
suppressMessages(library(mlt)); W <- commandArgs(TRUE)[1]; T <- read.csv(file.path(W, "designs.csv")); C <- read.csv(file.path(W, "theta_mltpy.csv")); F <- read.csv(file.path(W, "fits_v18.csv"))
for (i in seq_len(nrow(T))) { t <- T[i, ]; d <- read.csv(file.path(W, paste0(t$name, ".csv"))); d$y <- as.numeric(d$y); if (is.na(t$Mx)) d$x <- factor(d$x)
  By <- Bernstein_basis(numeric_var("y", support = c(t$a, t$b), bounds = c(-Inf, Inf)), order = t$My, ui = "increasing")
  I <- if (is.na(t$Mx)) as.basis(~ x - 1, data = d) else Bernstein_basis(numeric_var("x", support = c(t$xa, t$xb)), order = t$Mx)
  m <- mlt(ctm(By, interacting = I, sumconstr = FALSE, todistr = t$dist), data = d, dofit = FALSE); p <- C$theta[C$name == t$name]; names(p) <- names(coef(m)); coef(m) <- p
  cat(sprintf("%-24s R logLik at mltpy's theta %.6f | R default %.6f | difference %+.6f\n", t$name, c(logLik(m)), F$ll[F$name == t$name & F$fit == "v18:default"], c(logLik(m)) - F$ll[F$name == t$name & F$fit == "v18:default"])) }
