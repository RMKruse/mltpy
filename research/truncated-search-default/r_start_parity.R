# R's data-driven start (mlt:::.mlt_start) on the #234 parity designs.
# Usage: Rscript research/truncated-search-default/r_start_parity.R <designs.csv> <out.json>
# Order-6 Bernstein basis on the range widened by 10% (exponential: lower end 0),
# before any lift onto support rows (R has none).
suppressMessages(library(mlt))
args <- commandArgs(TRUE)
D <- read.csv(args[1])
spec <- list(d1_normal_X_w_off_ties = c("Normal", "X"), d2_logistic_plain = c("Logistic", ""),
             d3_exponential_X = c("Exponential", "X"), d4_minev_heavyties_w = c("MinExtrVal", "X"))
res <- list()
for (nm in names(spec)) {
  d <- D[D$design == nm, ]
  a <- min(d$y) - 0.1 * diff(range(d$y)); b <- max(d$y) + 0.1 * diff(range(d$y))
  if (spec[[nm]][1] == "Exponential") a <- 0
  yv <- numeric_var("y", support = c(a, b))
  B <- Bernstein_basis(yv, order = 6, ui = "increasing")
  m <- if (spec[[nm]][2] == "X") {
    ctm(B, shifting = ~ x1 + x2, data = d, todistr = spec[[nm]][1])
  } else {
    ctm(B, todistr = spec[[nm]][1])
  }
  yr <- R(d$y)
  s <- mlt:::.mlt_start(model = m, data = d, y = yr,
                        pstart = mlt:::pstart(yr, weights = d$w),
                        offset = d$off, weights = d$w)
  res[[nm]] <- list(support = c(a, b), start = unname(s))
}
res$r_version <- R.version.string
res$mlt_version <- as.character(packageVersion("mlt"))
writeLines(jsonlite::toJSON(res, digits = NA, auto_unbox = TRUE), args[2])
