#!/usr/bin/env Rscript

# Render a review-only contact sheet for completed Paper 1 main-text figures.
# This script never regenerates publication figures or reads solver outputs.

suppressPackageStartupMessages({
  if (!requireNamespace("png", quietly = TRUE)) {
    stop("The png R package is required")
  }
  library(grid)
})

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args) >= 1L) normalizePath(args[[1]], mustWork = TRUE) else getwd()
out <- if (length(args) >= 2L) args[[2]] else file.path(
  root, "results/validation/completed_main_figure_contact_sheet_20260802.png"
)

figures <- c(
  "F1 Methods overview" = "results/production/methods_overview/paper1_methods_overview.png",
  "F2 Packed-bed benchmark" = "results/production/published_benchmark/published_dispersion_validation.png",
  "F3 Pore accessibility" = "results/production/delaunay_stage2/delaunay_pore_throat_accessibility.png",
  "F4 BTC response landscape" = "results/production/open_outlet_evidence/figures/open_outlet_btc_matrix.png",
  "F5 First passage" = "results/production/open_outlet_evidence/figures/open_outlet_first_passage_survival.png",
  "F6 Descriptor transfer" = "results/production/open_outlet_evidence/figures/mechanistic_descriptor_comparison.png",
  "F7 Stagewise penetration" = "results/production/static_dynamic_entry_mechanism/static_dynamic_entry_mechanism.png",
  "F8 Equal-volume numerical CT" = "results/production/equal_volume_independent_ct/summary/equal_volume_independent_ct.png",
  "F9 High-loading numerical CT" = "results/production/geometric_clogging/geometric_clogging_ct_summary.png",
  "F10 Outlet--bed response" = "results/production/geometric_clogging/breakthrough_vs_hydraulic_degradation.png",
  "F11 Model-form sensitivity" = "results/production/model_form_physics/terminal_model_form_sensitivity.png"
)

paths <- file.path(root, unname(figures))
missing <- paths[!file.exists(paths) | file.info(paths)$size <= 0]
if (length(missing) > 0L) {
  stop("Missing completed main figure(s): ", paste(missing, collapse = ", "))
}

dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
panel_labels <- names(figures)
panel_paths <- paths
panel_notes <- rep(NA_character_, length(panel_paths))

device_width <- 3600
device_height <- 3000
png(filename = out, width = device_width, height = device_height, res = 180, bg = "white")
on.exit(dev.off(), add = TRUE)

n_col <- 4L
n_row <- 3L
grid.newpage()
pushViewport(viewport(layout = grid.layout(n_row, n_col)))

cell_aspect <- (device_width / n_col) / (device_height / n_row)
content_height <- 0.82
content_aspect <- cell_aspect / content_height

for (i in seq_along(panel_labels)) {
  row <- ((i - 1L) %/% n_col) + 1L
  col <- ((i - 1L) %% n_col) + 1L
  pushViewport(viewport(layout.pos.row = row, layout.pos.col = col))
  if (is.na(panel_paths[[i]])) {
    grid.rect(gp = gpar(col = "#E8EBF0", fill = "#FAFBFC", lwd = 1))
    grid.text(
      panel_labels[[i]], x = 0.03, y = 0.965, just = c("left", "top"),
      gp = gpar(fontfamily = "Helvetica", fontsize = 10, fontface = "bold", col = "#7A8494")
    )
    grid.text(
      panel_notes[[i]],
      gp = gpar(fontfamily = "Helvetica", fontsize = 9, col = "#7A8494")
    )
  } else {
    grid.rect(gp = gpar(col = "#D9DEE7", fill = "white", lwd = 1.2))
    grid.text(
      panel_labels[[i]], x = 0.03, y = 0.965, just = c("left", "top"),
      gp = gpar(fontfamily = "Helvetica", fontsize = 10, fontface = "bold", col = "#233047")
    )
    image <- png::readPNG(panel_paths[[i]])
    image_aspect <- dim(image)[2] / dim(image)[1]
    if (image_aspect >= content_aspect) {
      draw_width <- 0.94
      draw_height <- draw_width * cell_aspect / image_aspect
    } else {
      draw_height <- content_height
      draw_width <- draw_height * image_aspect / cell_aspect
    }
    grid.raster(
      image, x = 0.5, y = 0.44,
      width = unit(draw_width, "npc"), height = unit(draw_height, "npc"),
      interpolate = TRUE
    )
  }
  popViewport()
}

first_blank <- length(panel_labels) + 1L
if (first_blank <= n_row * n_col) {
  for (i in first_blank:(n_row * n_col)) {
    row <- ((i - 1L) %/% n_col) + 1L
    col <- ((i - 1L) %% n_col) + 1L
    pushViewport(viewport(layout.pos.row = row, layout.pos.col = col))
    grid.rect(gp = gpar(col = "#F0F2F5", fill = "white", lwd = 0.8))
    popViewport()
  }
}

message(normalizePath(out, mustWork = FALSE))
