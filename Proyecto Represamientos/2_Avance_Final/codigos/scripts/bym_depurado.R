# BYM con las variables que sobrevivieron la secuencia logística -> BN -> SAR (ver analisis_final_represamiento.py)
#   Rscript bym_depurado.R 1   (sin log Vf)     Rscript bym_depurado.R 2   (con log Vf); sin argumento corre los dos
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(CARBayes))
dir <- "D:/Maestria/Avance2/salidas"
d <- read.csv(file.path(dir, "car", "car_datos.csv")); e <- read.csv(file.path(dir, "car", "car_vecinos.csv"))
vars <- c("Pct_conect", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea")
n <- nrow(d); W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W)); d$logA <- log(d$Area_km2)
set.seed(42)
modelos <- list(vars, c(vars, "log_Vf"))
arg <- commandArgs(trailingOnly = TRUE); if (length(arg)) modelos <- modelos[as.integer(arg)]
for (vs in modelos) {
  f <- as.formula(paste("n_mm ~", paste(vs, collapse = " + "), "+ offset(logA)"))
  m <- S.CARbym(f, family = "poisson", data = d, W = W, burnin = 10000, n.sample = 40000, thin = 10, verbose = FALSE)
  s <- m$summary.results[seq_len(length(vs) + 1), ]
  cat("\nVariables:", paste(vs, collapse = ", "), "\nDIC =", round(m$modelfit[["DIC"]], 1), " WAIC =", round(m$modelfit[["WAIC"]], 1), "\n")
  print(round(cbind(RR = exp(s[, "Mean"]), inf = exp(s[, "2.5%"]), sup = exp(s[, "97.5%"])), 3))
}
