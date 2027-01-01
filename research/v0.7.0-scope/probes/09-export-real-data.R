# Real data for the 09 corpus: R's own copies, written once with 17 digits.
#   Rscript 09-export-real-data.R <outdir>
out <- commandArgs(TRUE)[1]
w <- function(d, f) write.csv(format(d, digits = 17, trim = TRUE), file.path(out, f),
                              row.names = FALSE, quote = FALSE)
w(data.frame(y = faithful$eruptions, x = faithful$waiting), "faithful.csv")
data("Boston", package = "MASS")
w(Boston[, c("medv", "lstat", "rm", "crim", "nox", "age", "dis")], "boston.csv")
w(data.frame(y = ChickWeight$weight, x = ChickWeight$Time), "chick.csv")
w(data.frame(y = iris$Sepal.Length, g = as.integer(iris$Species) - 1L,
             z = as.numeric(scale(iris$Petal.Width))), "iris.csv")
a <- na.omit(airquality)
w(data.frame(y = a$Ozone, x = a$Temp, z = as.numeric(scale(a$Wind)),
             g = a$Month - 5L), "airquality.csv")
data("GBSG2", package = "TH.data")
w(data.frame(time = GBSG2$time, cens = GBSG2$cens,
             horTh = as.integer(GBSG2$horTh) - 1L,
             age = as.numeric(scale(GBSG2$age)), tsize = as.numeric(scale(GBSG2$tsize)),
             pnodes = as.numeric(scale(log(GBSG2$pnodes)))), "gbsg2.csv")
