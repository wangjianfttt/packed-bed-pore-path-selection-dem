# Shared visual language for all Paper 1 figures.
# Numerical transformations remain in the individual renderers; this file only
# controls typography, colour, spacing, panel labels and export quality.

paper1_palette <- c(
  ink = "#111111",
  muted = "#4A4A4A",
  grid = "#D7D7D7",
  blue = "#1479FF",
  blue_dark = "#0057B8",
  blue_light = "#BFDFFF",
  red = "#E54747",
  red_dark = "#B51F2E",
  red_light = "#F4B6B6",
  grey = "#7A7A7A",
  grey_light = "#E7E7E7",
  teal = "#0057B8",
  teal_light = "#BFDFFF",
  ochre = "#111111",
  ochre_light = "#E7E7E7",
  rose = "#E54747",
  rose_light = "#F4B6B6",
  lilac = "#B51F2E",
  lilac_light = "#F4B6B6"
)

paper1_series <- unname(paper1_palette[c("ink", "blue", "red", "blue_dark", "red_dark")])

paper1_font_family <- if ("Helvetica" %in% systemfonts::system_fonts()$family) "Helvetica" else "Arial"

paper1_theme <- function(base_size = 7.8, base_family = paper1_font_family) {
  ggplot2::theme_classic(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      text = ggplot2::element_text(colour = paper1_palette[["ink"]]),
      axis.line = ggplot2::element_line(linewidth = 0.78, colour = "black"),
      axis.ticks = ggplot2::element_line(linewidth = 0.70, colour = "black"),
      axis.ticks.length = grid::unit(1.7, "mm"),
      axis.title = ggplot2::element_text(size = base_size, margin = ggplot2::margin(t = 2, r = 2, b = 2, l = 2)),
      axis.text = ggplot2::element_text(size = base_size - 0.5),
      legend.title = ggplot2::element_blank(),
      legend.text = ggplot2::element_text(size = base_size - 0.7),
      legend.key.height = grid::unit(3.2, "mm"),
      legend.key.width = grid::unit(6.0, "mm"),
      legend.spacing.x = grid::unit(0.7, "mm"),
      strip.background = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(size = base_size - 0.1, face = "bold"),
      panel.border = ggplot2::element_rect(fill = NA, colour = "black", linewidth = 0.76),
      panel.grid = ggplot2::element_blank(),
      plot.title = ggplot2::element_text(size = base_size + 0.7, face = "bold", hjust = 0),
      plot.subtitle = ggplot2::element_text(size = base_size - 0.3, colour = paper1_palette[["muted"]]),
      plot.tag = ggplot2::element_text(size = 8.0, face = "bold", colour = paper1_palette[["ink"]]),
      plot.tag.position = c(0.01, 0.99),
      plot.margin = ggplot2::margin(3.0, 3.5, 3.0, 3.5)
    )
}

paper1_tagged <- function(plot, tag) {
  plot + ggplot2::labs(tag = tag) + paper1_theme()
}

paper1_export <- function(plot, base, width_mm = 183, height_mm = 115, dpi = 600) {
  dir.create(dirname(base), recursive = TRUE, showWarnings = FALSE)
  width_in <- width_mm / 25.4
  height_in <- height_mm / 25.4
  raw_pdf <- paste0(base, ".cairo.pdf")
  final_pdf <- paste0(base, ".pdf")
  grDevices::cairo_pdf(raw_pdf, width = width_in, height = height_in,
                       family = paper1_font_family)
  print(plot)
  grDevices::dev.off()
  ghostscript <- Sys.which("gs")
  if (nzchar(ghostscript)) {
    status <- system2(ghostscript, c(
      "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
      "-dCompatibilityLevel=1.5", "-dEmbedAllFonts=true",
      paste0("-sOutputFile=", shQuote(final_pdf)), shQuote(raw_pdf)
    ))
    if (status != 0L) stop("Ghostscript PDF normalization failed: ", final_pdf)
    unlink(raw_pdf)
  } else {
    file.copy(raw_pdf, final_pdf, overwrite = TRUE)
    unlink(raw_pdf)
  }
  svglite::svglite(paste0(base, ".svg"), width = width_in, height = height_in,
                   system_fonts = list(sans = paper1_font_family))
  print(plot)
  grDevices::dev.off()
  ragg::agg_tiff(paste0(base, ".tiff"), width = width_mm, height = height_mm,
                 units = "mm", res = dpi, background = "white", compression = "lzw")
  print(plot)
  grDevices::dev.off()
  ragg::agg_png(paste0(base, ".png"), width = width_mm, height = height_mm,
                units = "mm", res = 300, background = "white")
  print(plot)
  grDevices::dev.off()
  grDevices::cairo_ps(paste0(base, ".eps"), width = width_in, height = height_in,
                      family = paper1_font_family, onefile = FALSE, fallback_resolution = dpi)
  print(plot)
  grDevices::dev.off()
}
