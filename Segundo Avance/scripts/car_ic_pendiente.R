# CAR con pendiente espacial del índice de conectividad (cap. 12 del libro, modelo m6):
# además del intercepto espacial (besag), el efecto del IC cambia de cuenca a cuenca con otro besag.
#   Rscript car_ic_pendiente.R D:/Maestria/Avance2/salidas/car
args <- commandArgs(trailingOnly = TRUE); dir <- args[1]
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(INLA))
d <- read.csv(file.path(dir, "car_datos.csv")); e <- read.csv(file.path(dir, "car_vecinos.csv"))
vars <- readLines(file.path(dir, "car_vars.txt")); n <- nrow(d)
W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W))
g <- inla.read.graph(W)
d$logA <- log(d$Area_km2); d$id <- seq_len(n); d$id2 <- seq_len(n)
base <- paste("n_mm ~", paste(vars, collapse = " + "), "+ offset(logA) + f(id, model = 'besag', graph = g, scale.model = TRUE)")
modelos <- list(
  "besag (pendiente del IC fija)" = base,
  "besag + pendiente espacial del IC" = paste(base, "+ f(id2, Pct_conect, model = 'besag', graph = g, scale.model = TRUE)"))
fil <- list()
for (nombre in names(modelos)) {
  m <- inla(as.formula(modelos[[nombre]]), family = "poisson", data = d,
            control.compute = list(dic = TRUE, waic = TRUE), control.predictor = list(compute = TRUE))
  b <- m$summary.fixed["Pct_conect", ]
  fil[[nombre]] <- data.frame(modelo = nombre, DIC = m$dic$dic, WAIC = m$waic$waic, pD = m$dic$p.eff,
                              RR_IC_global = exp(b$mean), RR_inf = exp(b[["0.025quant"]]), RR_sup = exp(b[["0.975quant"]]))
  cat(nombre, ": DIC =", round(m$dic$dic, 1), " WAIC =", round(m$waic$waic, 1), "\n")
  if (grepl("espacial", nombre)) {
    s <- m$summary.random$id2
    out <- data.frame(fila = seq_len(n), beta_IC_local = b$mean + s$mean,
                      RR_IC_local = exp(b$mean + s$mean),
                      prob_pos = 1 - mapply(function(mu, sd) pnorm(0, mu, sd), b$mean + s$mean, sqrt(b$sd^2 + s$sd^2)))
    write.csv(out, file.path(dirname(dir), "mejoras", "car_ic_pendiente_local.csv"), row.names = FALSE)
    h <- m$summary.hyperpar; print(h[, c("mean", "0.025quant", "0.975quant")])
  }
}
write.csv(do.call(rbind, fil), file.path(dirname(dir), "mejoras", "car_ic_pendiente_ajuste.csv"), row.names = FALSE)
print(do.call(rbind, fil))
