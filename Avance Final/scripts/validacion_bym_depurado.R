# Validación cruzada espacial del BYM depurado (mismas particiones que validacion_areas.py)
#   Rscript validacion_bym_depurado.R <1: sin log Vf | 2: con log Vf> <burnin> <n.sample> <thin> [particiones]
args <- commandArgs(trailingOnly = TRUE); q <- as.integer(args[1:4])
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); suppressPackageStartupMessages(library(CARBayes))
base <- "D:/Maestria/Avance2/salidas"
d <- read.csv(file.path(base, "car", "car_datos.csv")); e <- read.csv(file.path(base, "car", "car_vecinos.csv"))
fold <- read.csv(file.path(base, "validacion", "particiones.csv"))$fold
folds <- if (length(args) >= 5) as.integer(strsplit(args[5], ",")[[1]]) else 1:10
vars <- c("Pct_conect", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea", if (q[1] == 2) "log_Vf")
n <- nrow(d); W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W)); d$logA <- log(d$Area_km2)
f <- as.formula(paste("y ~", paste(vars, collapse = " + "), "+ offset(logA)"))
salida <- file.path(base, "validacion", paste0("pred_bym_dep", q[1], ".csv"))
for (k in folds) {
  t0 <- Sys.time(); d$y <- d$n_mm; d$y[fold == k] <- NA; set.seed(100 + k)
  m <- S.CARbym(f, family = "poisson", data = d, W = W, burnin = q[2], n.sample = q[3], thin = q[4], verbose = FALSE)
  r <- data.frame(id = which(fold == k), fold = k, mu_BYM = as.numeric(m$fitted.values)[fold == k])
  if (file.exists(salida)) { a <- read.csv(salida); r <- rbind(a[a$fold != k, ], r) }
  write.csv(r, salida, row.names = FALSE)
  cat("particion", k, round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), "min\n"); rm(m); invisible(gc())
}
