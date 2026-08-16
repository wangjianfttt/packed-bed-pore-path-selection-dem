#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: render_rescue_graphical_abstract.R OUT_BASE PATHWAY_LABEL")
}
out_base <- args[[1]]
pathway_label <- args[[2]]
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

navy <- "#176BFF"
sky <- "#65A7FF"
green <- "#E84747"
vermilion <- "#C52E2E"
amber <- "#202020"
pale_blue <- "#EAF1FA"
pale_green <- "#E5F4EF"
pale_gold <- "#FBF2D8"
bed_face <- "#D9DDE2"
bed_edge <- "#7B8491"
ink <- "#24303B"

draw_circle <- function(x, y, r, fill, border = ink, lwd = 1) {
  symbols(x, y, circles = r, inches = FALSE, add = TRUE,
          bg = fill, fg = border, lwd = lwd)
}

draw_arrow <- function(x0, y0, x1, y1, col = ink, lwd = 1.2) {
  arrows(x0, y0, x1, y1, length = 0.012, angle = 25, code = 2,
         col = col, lwd = lwd)
}

draw_graphical_abstract <- function() {
  par(mar = c(0, 0, 0, 0), family = "sans", xpd = NA)
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(0, 1))

  text(0.02, 0.94, "(a)", font = 2, cex = 0.95, adj = c(0, 0.5))
  text(0.062, 0.94, "Equal supplied fine-solid volume", font = 2,
       cex = 0.91, adj = c(0, 0.5))
  rect(0.028, 0.17, 0.305, 0.82, col = "#FAFBFC", border = "#A6AFB9", lwd = 1)
  small_x <- rep(seq(0.078, 0.213, length.out = 4), each = 2)
  small_y <- rep(c(0.58, 0.68), 4)
  for (i in seq_along(small_x)) draw_circle(small_x[[i]], small_y[[i]], 0.010, sky, navy, 1.1)
  text(0.17, 0.53, expression(8 %*% d[f]/d[p] == 0.10), col = navy, cex = 0.9)
  draw_circle(0.17, 0.34, 0.027, "#E84747", "#A62020", 1.1)
  text(0.17, 0.245, expression(1 %*% d[f]/d[p] == 0.20), col = "#A62020", cex = 0.9)
  text(0.17, 0.12, "size varies; supplied volume is fixed", cex = 0.86)

  text(0.35, 0.94, "(b)", font = 2, cex = 0.95, adj = c(0, 0.5))
  text(0.392, 0.94, "Serial pathway selection", font = 2,
       cex = 0.95, adj = c(0, 0.5))
  rect(0.385, 0.18, 0.67, 0.81, col = "#FCFCFC", border = ink, lwd = 1.1)
  grid_x <- seq(0.402, 0.65, length.out = 12)
  grid_y <- seq(0.225, 0.625, length.out = 7)
  for (row in seq_along(grid_y)) {
    offset <- ifelse(row %% 2L == 0L, 0.010, 0)
    for (x in grid_x) {
      xx <- x + offset
      if (xx < 0.663) draw_circle(xx, grid_y[[row]], 0.0085, bed_face, "#9AA4AE", 0.7)
    }
  }
  segments(0.67, 0.15, 0.67, 0.83, col = green, lwd = 1.1, lty = 2)
  text(0.67, 0.855, "outlet", col = green, cex = 0.76)
  rect(0.397, 0.652, 0.548, 0.79, col = "#FAFBFC", border = NA)
  text(0.405, 0.765, "1  static access", col = ink,
       cex = 0.86, adj = c(0, 0.5), font = 2)
  text(0.405, 0.72, "2  dynamic entry", col = navy,
       cex = 0.86, adj = c(0, 0.5), font = 2)
  text(0.405, 0.675, "3  path migration", col = navy,
       cex = 0.86, adj = c(0, 0.5), font = 2)
  text(0.455, 0.225, "return", col = vermilion, cex = 0.86)
  text(0.36, 0.68, expression(u[g]), col = navy, cex = 0.9)
  draw_arrow(0.345, 0.61, 0.415, 0.61, navy, 1.2)
  draw_arrow(0.315, 0.50, 0.355, 0.50, ink, 1.0)

  exchanged_path_a <- data.frame(
    x = c(0.36, 0.405, 0.43, 0.475, 0.52, 0.56, 0.59, 0.62, 0.69),
    y = c(0.58, 0.55, 0.61, 0.53, 0.59, 0.49, 0.52, 0.52, 0.52)
  )
  exchanged_path_b <- data.frame(
    x = c(0.36, 0.40, 0.44, 0.48, 0.52, 0.56),
    y = c(0.60, 0.62, 0.57, 0.63, 0.54, 0.59)
  )
  lines(exchanged_path_a, col = navy, lwd = 1.7)
  lines(exchanged_path_b, col = sky, lwd = 1.2, lty = 2)
  points(0.435, 0.61, pch = 18, col = navy, cex = 1.1)
  lines(c(0.36, 0.40, 0.44, 0.48, 0.52, 0.56),
        c(0.55, 0.51, 0.58, 0.48, 0.52, 0.47), col = green, lwd = 1.2, lty = 3)
  points(0.57, 0.46, pch = 5, col = green, cex = 1.1, lwd = 1.2)
  segments(0.36, 0.47, 0.57, 0.47, col = amber, lwd = 1.3, lty = 3)
  lines(c(0.36, 0.41, 0.46, 0.50, 0.46), c(0.34, 0.35, 0.29, 0.37, 0.40),
        col = vermilion, lwd = 1.5, lty = 2)
  points(0.46, 0.40, pch = 0, col = vermilion, cex = 0.9, lwd = 1.2)
  text(0.52, 0.105, pathway_label,
       col = navy, cex = 0.82, font = 2)

  draw_arrow(0.705, 0.50, 0.742, 0.50, ink, 1.0)
  text(0.72, 0.94, "(c)", font = 2, cex = 0.95, adj = c(0, 0.5))
  text(0.762, 0.94, "Complementary outcomes", font = 2,
       cex = 0.91, adj = c(0, 0.5))
  text(0.765, 0.815, "Outlet release", col = navy, font = 2, cex = 0.88, adj = c(0, 0.5))
  text(0.765, 0.745, expression(italic(BTC)), col = navy, cex = 0.82, adj = c(0, 0.5))
  segments(0.765, 0.575, 0.97, 0.575, col = "#7B8491", lwd = 0.8)
  segments(0.765, 0.575, 0.765, 0.75, col = "#7B8491", lwd = 0.8)
  btc_x <- c(0.765, 0.80, 0.83, 0.86, 0.89, 0.925, 0.97)
  btc_y <- c(0.575, 0.575, 0.585, 0.61, 0.655, 0.70, 0.73)
  polygon(c(btc_x, rev(btc_x)), c(btc_y, rep(0.575, length(btc_x))),
          col = pale_blue, border = NA)
  lines(btc_x, btc_y, col = navy, lwd = 1.8)
  text(0.97, 0.54, expression(italic(t)), cex = 0.8)
  text(0.86, 0.51, "distinct observables", font = 2, cex = 0.82)
  segments(0.78, 0.485, 0.95, 0.485, col = "#C7CCD2", lwd = 0.8)

  text(0.765, 0.445, "Bed response", col = green, font = 2,
       cex = 0.92, adj = c(0, 0.5))
  text(0.865, 0.405, "occupation + structure",
       col = vermilion, cex = 0.92)
  rect(0.765, 0.235, 0.97, 0.38, col = "#FAFBFC", border = "#A6AFB9", lwd = 0.8)
  mini_x <- rep(seq(0.778, 0.955, length.out = 12), each = 3)
  mini_y <- rep(c(0.265, 0.31, 0.35), 12)
  for (i in seq_along(mini_x)) draw_circle(mini_x[[i]], mini_y[[i]], 0.0055, bed_face, "#9AA4AE", 0.55)
  fine_positions <- data.frame(x = c(0.779, 0.789, 0.803, 0.824), y = c(0.278, 0.325, 0.302, 0.342))
  points(fine_positions, pch = 16, col = c(vermilion, vermilion, amber, amber), cex = 1.0)
  connected_path <- data.frame(
    x = c(0.77, 0.79, 0.81, 0.84, 0.88, 0.91, 0.94, 0.968),
    y = c(0.35, 0.33, 0.34, 0.35, 0.315, 0.33, 0.32, 0.30)
  )
  lines(connected_path, col = green, lwd = 1.3)
  text(0.865, 0.19, "porosity + resistance", cex = 0.98)
  text(0.865, 0.115, "paired monitoring", cex = 0.95, font = 2)
}

outputs <- paste0(out_base, c(".svg", ".pdf", ".tiff", ".png"))
svglite::svglite(outputs[[1]], width = 10, height = 4, bg = "white")
draw_graphical_abstract(); dev.off()
cairo_pdf(outputs[[2]], width = 10, height = 4, family = "sans", bg = "white")
draw_graphical_abstract(); dev.off()
ragg::agg_tiff(outputs[[3]], width = 5000, height = 2000, units = "px",
               res = 500, compression = "lzw", background = "white")
draw_graphical_abstract(); dev.off()
ragg::agg_png(outputs[[4]], width = 3000, height = 1200, units = "px",
              res = 300, background = "white")
draw_graphical_abstract(); dev.off()

cat(sprintf("GRAPHICAL_ABSTRACT_R_COMPLETE output=%s\n", out_base))
