# Validación cruzada espacial del BYM (mismas particiones que validacion_areas.py)
# Las cuencas de prueba entran con n_mm = NA: CARBayes las predice con su efecto espacial y las vecinas.
#   Rscript validacion_bym.R <burnin> <n.sample> <thin> [particiones, p. ej. 1,2]
args <- commandArgs(trailingOnly = TRUE)
BURN <- as.integer(args[1]); NS <- as.integer(args[2]); TH <- as.integer(args[3])
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(CARBayes))
base <- "D:/Maestria/Avance2/salidas"
d <- read.csv(file.path(base, "car", "car_datos.csv"))
e <- read.csv(file.path(base, "car", "car_vecinos.csv"))
vars <- readLines(file.path(base, "car", "car_vars.txt"))
fold <- read.csv(file.path(base, "validacion", "particiones.csv"))$fold
folds <- if (length(args) >= 4) as.integer(strsplit(args[4], ",")[[1]]) else sort(unique(fold))
n <- nrow(d)
W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W))
d$logA <- log(d$Area_km2)
f <- as.formula(paste("y ~", paste(vars, collapse = " + "), "+ offset(logA)"))
salida <- file.path(base, "validacion", "pred_bym.csv")
for (k in folds) {
  t0 <- Sys.time()
  d$y <- d$n_mm; d$y[fold == k] <- NA
  set.seed(100 + k)
  m <- S.CARbym(f, family = "poisson", data = d, W = W, burnin = BURN, n.sample = NS, thin = TH, verbose = FALSE)
  mu <- as.numeric(m$fitted.values)
  r <- data.frame(id = which(fold == k), fold = k, mu_BYM = mu[fold == k])
  write.csv(r, salida, row.names = FALSE, append = FALSE)
  if (file.exists(paste0(salida, ".acum"))) {
    acum <- read.csv(paste0(salida, ".acum")); acum <- rbind(acum[acum$fold != k, ], r)
  } else acum <- r
  write.csv(acum, paste0(salida, ".acum"), row.names = FALSE)
  cat("partición", k, ":", sum(fold == k), "cuencas en",
      round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
cat("Listo\n")
