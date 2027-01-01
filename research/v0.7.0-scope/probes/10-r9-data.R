# R9: nine designs of my own (typical sizes; the first two are meant to be easy).
# name, y, x (or stratum), order y, order x (NA = one-hot), base. Writes one csv per design + designs.csv.
out <- commandArgs(TRUE)[1]; dir.create(out, showWarnings = FALSE, recursive = TRUE)
set.seed(7001); D <- list()
add <- function(name, y, x, My, Mx, dist) D[[name]] <<- list(y = as.numeric(y), x = as.numeric(x), My = My, Mx = Mx, dist = dist)
n <- 500; x <- runif(n); add("easy_4x2_n500", x + .5 * rnorm(n), x, 4, 2, "Normal")
n <- 800; g <- sample(0:1, n, TRUE); add("easy_oh2_4_n800", .8 * g + rlogis(n), g, 4, NA, "Logistic")
n <- 300; x <- runif(n); add("locscale_6x3_n300", sin(4 * x) + (.4 + .5 * x) * rnorm(n), x, 6, 3, "Normal")
n <- 1000; x <- runif(n); add("skew_6x4_n1000", 2 * x + rgamma(n, 2 + 2 * x), x, 6, 4, "Logistic")
n <- 600; x <- runif(n); add("weibull_6x3_n600", (1 + x) * rweibull(n, 1 + 1.5 * x), x, 6, 3, "MinExtrVal")
data(faithful); add("faithful_6x3_n272", faithful$eruptions, faithful$waiting, 6, 3, "Normal")
data(quakes); add("quakes_6x3_n1000", quakes$depth, quakes$long, 6, 3, "Normal")
data(ChickWeight); add("chick_diet_oh4_6_n578", ChickWeight$weight, as.integer(ChickWeight$Diet) - 1, 6, NA, "Normal")
add("chick_time_6x3_n578", ChickWeight$weight, ChickWeight$Time, 6, 3, "Normal")
T <- NULL
for (k in names(D)) { d <- D[[k]]; r <- range(d$y); e <- .02 * diff(r); rx <- range(d$x)
  write.csv(format(data.frame(y = d$y, x = d$x), digits = 17), file.path(out, paste0(k, ".csv")), row.names = FALSE, quote = FALSE)
  T <- rbind(T, data.frame(name = k, n = length(d$y), My = d$My, Mx = d$Mx, dist = d$dist, a = r[1] - e, b = r[2] + e, xa = rx[1], xb = rx[2])) }
T[c("a", "b", "xa", "xb")] <- lapply(T[c("a", "b", "xa", "xb")], format, digits = 17)
write.csv(T, file.path(out, "designs.csv"), row.names = FALSE, quote = FALSE); print(T)
