# Modelos CAR (cap. 12 del libro, CARBayes) y CAR + efecto de región (cap. 14, INLA)
# Lo llama 08_car_gwr.ipynb:  Rscript car_inla.R <carpeta> <burnin> <n.sample> <thin>
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
BURN <- as.integer(args[2]); NS <- as.integer(args[3]); TH <- as.integer(args[4])
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages(library(CARBayes))

d <- read.csv(file.path(dir, "car_datos.csv"))
e <- read.csv(file.path(dir, "car_vecinos.csv"))
vars <- readLines(file.path(dir, "car_vars.txt"))
n <- nrow(d)
W <- matrix(0, n, n); W[cbind(e$i, e$j)] <- 1; W <- pmax(W, t(W))   # binaria y simétrica
d$logA <- log(d$Area_km2)
f <- as.formula(paste("n_mm ~", paste(vars, collapse = " + "), "+ offset(logA)"))

ajuste <- list(); coefs <- list(); efectos <- list(); ajustados <- list()
guardar_carbayes <- function(nombre, m, efecto = NULL) {
  s <- m$summary.results
  geweke <- max(abs(s[seq_len(length(vars) + 1), "Geweke.diag"]), na.rm = TRUE)
  rho <- if ("rho" %in% rownames(s)) s["rho", "Mean"] else NA
  ajuste[[nombre]] <<- data.frame(modelo = nombre, DIC = m$modelfit[["DIC"]], WAIC = m$modelfit[["WAIC"]],
                                  pD = m$modelfit[["p.d"]], rho = rho, Geweke_max = geweke)
  b <- s[seq_len(length(vars) + 1), ]
  coefs[[nombre]] <<- data.frame(modelo = nombre, variable = rownames(b), beta = b[, "Mean"], RR = exp(b[, "Mean"]),
                                 RR_inf = exp(b[, "2.5%"]), RR_sup = exp(b[, "97.5%"]))
  ajustados[[nombre]] <<- as.numeric(m$fitted.values)
  if (!is.null(efecto)) efectos[[nombre]] <<- colMeans(as.matrix(efecto))
  cat(nombre, ": DIC =", round(m$modelfit[["DIC"]]), " rho =", round(rho, 3), " Geweke máx =", round(geweke, 2), "\n")
}

set.seed(42)
t0 <- Sys.time()
m0 <- S.glm(f, family = "poisson", data = d, burnin = BURN, n.sample = NS, thin = TH, verbose = FALSE)
guardar_carbayes("Poisson sin espacio", m0)
m1 <- S.CARleroux(f, family = "poisson", data = d, W = W, rho = 1, burnin = BURN, n.sample = NS, thin = TH, verbose = FALSE)
guardar_carbayes("ICAR", m1, m1$samples$phi)
m2 <- S.CARleroux(f, family = "poisson", data = d, W = W, burnin = BURN, n.sample = NS, thin = TH, verbose = FALSE)
guardar_carbayes("Leroux", m2, m2$samples$phi)
m3 <- S.CARbym(f, family = "poisson", data = d, W = W, burnin = BURN, n.sample = NS, thin = TH, verbose = FALSE)
guardar_carbayes("BYM", m3, m3$samples$psi)
cat("CARBayes listo en", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

# --- INLA: CAR (besag) y CAR + región (cap. 14) ---------------------------------------
if (requireNamespace("INLA", quietly = TRUE)) {
  suppressPackageStartupMessages(library(INLA))
  d$id <- seq_len(n)
  g <- inla.read.graph(W)
  base <- paste("n_mm ~", paste(vars, collapse = " + "), "+ offset(logA)")
  modelos <- list(
    "INLA besag" = paste(base, "+ f(id, model = 'besag', graph = g, scale.model = TRUE)"),
    "INLA besag + región" = paste(base, "+ f(id, model = 'besag', graph = g, scale.model = TRUE) + f(region, model = 'iid')"))
  for (nombre in names(modelos)) {
    m <- inla(as.formula(modelos[[nombre]]), family = "poisson", data = d,
              control.compute = list(dic = TRUE, waic = TRUE), control.predictor = list(compute = TRUE))
    ajuste[[nombre]] <- data.frame(modelo = nombre, DIC = m$dic$dic, WAIC = m$waic$waic, pD = m$dic$p.eff, rho = NA, Geweke_max = NA)
    fx <- m$summary.fixed
    coefs[[nombre]] <- data.frame(modelo = nombre, variable = rownames(fx), beta = fx$mean, RR = exp(fx$mean),
                                  RR_inf = exp(fx[["0.025quant"]]), RR_sup = exp(fx[["0.975quant"]]))
    ajustados[[nombre]] <- m$summary.fitted.values$mean
    efectos[[nombre]] <- m$summary.random$id$mean[seq_len(n)]
    if (!is.null(m$summary.random$region)) {
      cat("Efecto de región (media):", round(m$summary.random$region$mean, 3), "\n")
      write.csv(m$summary.random$region, file.path(dir, "inla_region.csv"), row.names = FALSE)
    }
    cat(nombre, ": DIC =", round(m$dic$dic), "\n")
  }
} else {
  cat("INLA no está instalado: se omiten los modelos del cap. 14\n")
}

write.csv(do.call(rbind, ajuste), file.path(dir, "car_ajuste.csv"), row.names = FALSE)
write.csv(do.call(rbind, coefs), file.path(dir, "car_coeficientes.csv"), row.names = FALSE)
write.csv(as.data.frame(efectos, check.names = FALSE), file.path(dir, "car_efectos.csv"), row.names = FALSE)
write.csv(as.data.frame(ajustados, check.names = FALSE), file.path(dir, "car_ajustados.csv"), row.names = FALSE)
cat("Listo\n")
