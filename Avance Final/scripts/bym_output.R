# Output completo del BYM con 5 variables (IC, elevación, lluvia, ígnea y log Vf), con la misma semilla que bym_depurado.R 2
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); suppressPackageStartupMessages(library(CARBayes))
dir <- "D:/Maestria/Avance2/salidas"; d <- read.csv(file.path(dir, "car", "car_datos.csv")); e <- read.csv(file.path(dir, "car", "car_vecinos.csv"))
n <- nrow(d); W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W)); d$logA <- log(d$Area_km2); set.seed(42)
m <- S.CARbym(n_mm ~ Pct_conect + Z_media_m + Lluvia_media_anual_mm + Geo_Ignea + log_Vf + offset(logA), family = "poisson", data = d, W = W,
              burnin = 10000, n.sample = 40000, thin = 10, verbose = FALSE)
s <- m$summary.results; print(s); print(m$modelfit)
write.csv(data.frame(variable = sub("\\(Intercept\\)", "const", rownames(s)), media = s[, "Mean"], inf = s[, "2.5%"], sup = s[, "97.5%"],
                     n_ef = s[, "n.effective"], geweke = s[, "Geweke.diag"]), file.path(dir, "final", "output_bym.csv"), row.names = FALSE)
