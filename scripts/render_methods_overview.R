#!/usr/bin/env Rscript

# R-only methodology overview for the compact Paper 1 manuscript.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
  library(svglite)
  library(ragg)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "paper1_figure_style.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: render_methods_overview.R OUTPUT_DIRECTORY")
out_dir <- normalizePath(args[[1]], mustWork = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

ink <- paper1_palette[["ink"]]
blue <- paper1_palette[["blue"]]
blue_light <- paper1_palette[["blue_light"]]
red <- paper1_palette[["red"]]
red_light <- paper1_palette[["red_light"]]
grey_light <- paper1_palette[["grey_light"]]
record_colour <- "#202020"
output_colour <- "#008A78"

box_layer <- function(xmin, xmax, ymin, ymax, fill, colour = ink, linewidth = 0.65) {
  annotate("rect", xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax,
           fill = fill, colour = colour, linewidth = linewidth)
}

# (a) Computational domain. The particle positions are explicitly schematic.
bed <- expand.grid(row = 0:7, col = 0:13)
bed$x <- 13 + 4.4 * bed$col + ifelse(bed$row %% 2 == 0, 0, 2.2)
bed$y <- 24 + 6.3 * bed$row
bed <- bed[bed$x <= 71, ]
fines <- data.frame(
  x = c(5.2, 7.0, 8.5, 11.2, 14.8, 18.3, 23.0, 31.0, 44.0, 59.0, 72.5, 79.0),
  y = c(35, 49, 62, 30, 57, 44, 68, 38, 56, 31, 48, 58),
  state = c(rep("released", 9), rep("crossed", 3))
)
p_domain <- ggplot() +
  box_layer(2, 11, 20, 76, "#F7F7F7") +
  box_layer(11, 73, 20, 76, "white") +
  box_layer(73, 84, 20, 76, "#F7F7F7") +
  geom_point(data = bed, aes(x, y), shape = 21, size = 5.0,
             fill = "#D9D9D9", colour = ink, stroke = 0.55) +
  geom_point(data = fines, aes(x, y, colour = state, fill = state),
             shape = 21, size = 1.75, stroke = 0.65) +
  scale_colour_manual(values = c(released = blue, crossed = red), guide = "none") +
  scale_fill_manual(values = c(released = blue_light, crossed = red_light), guide = "none") +
  annotate("segment", x = 6, xend = 31, y = 86, yend = 86,
           colour = blue, linewidth = 1.25,
           arrow = arrow(length = unit(2.4, "mm"), type = "closed")) +
  annotate("text", x = 18, y = 91, label = "prescribed~u[g]", parse = TRUE,
           colour = blue, size = 3.0, fontface = "bold") +
  annotate("segment", x = 67, xend = 67, y = 91, yend = 80,
           colour = ink, linewidth = 0.9,
           arrow = arrow(length = unit(2.1, "mm"), type = "closed")) +
  annotate("text", x = 70, y = 88, label = "g", size = 3.0, fontface = "bold") +
  annotate("segment", x = 73, xend = 73, y = 17, yend = 79,
           colour = red, linewidth = 0.85, linetype = "dashed") +
  annotate("text", x = 76.0, y = 49, label = "physical outlet   x = 45 mm",
           angle = 90, colour = red, size = 2.15, fontface = "bold") +
  annotate("text", x = 6.5, y = 14, label = "upstream\nplenum", size = 2.5) +
  annotate("text", x = 41, y = 13.5, label = "packed section\n45 x 15 x ~13 mm",
           size = 2.55, fontface = "bold") +
  annotate("text", x = 79.5, y = 14, label = "observation\nbuffer", size = 2.5) +
  annotate("segment", x = 11, xend = 73, y = 79, yend = 79,
           colour = ink, linewidth = 0.75) +
  annotate("text", x = 42, y = 82, label = "top wall: 1 micrometre above bed",
           size = 2.45) +
  annotate("point", x = 7, y = 1.5, shape = 21, size = 3.1,
           fill = "#D9D9D9", colour = ink, stroke = 0.55) +
  annotate("text", x = 10, y = 1.5, label = "bed particles", hjust = 0, size = 2.25) +
  annotate("point", x = 32, y = 1.5, shape = 21, size = 2.0,
           fill = blue_light, colour = blue, stroke = 0.65) +
  annotate("text", x = 35, y = 1.5, label = "fine particles", hjust = 0, size = 2.25) +
  annotate("point", x = 56, y = 1.5, shape = 21, size = 2.0,
           fill = red_light, colour = red, stroke = 0.65) +
  annotate("text", x = 59, y = 1.5, label = "first outlet crossing", hjust = 0, size = 2.25) +
  coord_cartesian(xlim = c(0, 86), ylim = c(0, 96), clip = "off") +
  labs(tag = "(a)", title = "Computational domain and event definition") +
  theme_void(base_family = paper1_font_family) +
  theme(plot.title = element_text(size = 8.2, face = "bold", hjust = 0.5),
        plot.tag = element_text(size = 8.5, face = "bold"),
        plot.margin = margin(3, 2, 2, 2, unit = "mm"))

# (b) Light, journal-style evidence chain with explicit inputs and outputs.
p_design <- ggplot() +
  annotate("text", x = c(14, 44, 69.5, 93.5), y = 91.5,
           label = c("Inputs", "DEM calculation", "Particle\nrecords", "Analysis\noutputs"),
           size = 2.25, fontface = "bold", colour = ink) +
  annotate("segment", x = c(4, 33, 61, 86), xend = c(24, 55, 78, 101),
           y = 84.0, yend = 84.0,
           colour = c(blue, red, record_colour, output_colour), linewidth = 0.85) +

  box_layer(3, 25, 62, 80, "#F3F8FF", blue, 0.65) +
  annotate("text", x = 14, y = 75, label = "Packed-bed\ngeometry", size = 2.10,
           fontface = "bold") +
  annotate("text", x = 14, y = 67, label = "3 independent beds\n10,000 particles each", size = 1.72) +
  box_layer(3, 25, 37, 55, "white", blue, 0.65) +
  annotate("text", x = 14, y = 50, label = "Fine-particle\nforcing", size = 2.05,
           fontface = "bold") +
  annotate("text", x = 14, y = 42, label = "df/dp, ug, Nf\nrelease / time window", size = 1.70) +

  box_layer(34, 55, 50, 72, "#FFF5F5", red, 0.75) +
  annotate("text", x = 44.5, y = 66, label = "DEM\ntransport", size = 2.15,
           fontface = "bold") +
  annotate("text", x = 44.5, y = 57.5, label = "Hertz contact\nparticle drag", size = 1.72) +
  box_layer(34, 55, 27, 41, "white", "#777777", 0.6) +
  annotate("text", x = 44.5, y = 36.5, label = "Component\nchecks", size = 1.95,
           fontface = "bold") +
  annotate("text", x = 44.5, y = 30.8, label = "collision / orifice / bed", size = 1.50) +

  box_layer(62, 78, 50, 72, "#F5F5F5", record_colour, 0.65) +
  annotate("text", x = 71, y = 66, label = "Particle-resolved\nrecords", size = 1.72,
           fontface = "bold") +
  annotate("text", x = 71, y = 57.5, label = "IDs + trajectories\nsaved states", size = 1.48) +

  box_layer(86, 101, 72, 83, "white", output_colour, 0.65) +
  box_layer(86, 101, 57, 68, "white", output_colour, 0.65) +
  box_layer(86, 101, 42, 53, "white", output_colour, 0.65) +
  box_layer(86, 101, 27, 38, "white", output_colour, 0.65) +
  annotate("text", x = 93.5, y = c(78.7, 63.7, 48.7, 33.7),
           label = c("BTC / RMST", "first passage\nand pathways",
                     "Delaunay\npore access", "numerical CT\nand resistance"),
           size = 1.55, fontface = "bold") +

  annotate("segment", x = 25, xend = 29, y = 69, yend = 69,
           colour = blue, linewidth = 0.75) +
  annotate("segment", x = 29, xend = 29, y = 69, yend = 64,
           colour = blue, linewidth = 0.75) +
  annotate("segment", x = 29, xend = 34, y = 64, yend = 64,
           colour = blue, linewidth = 0.75,
           arrow = arrow(length = unit(1.8, "mm"), type = "closed")) +
  annotate("segment", x = 25, xend = 29, y = 46, yend = 46,
           colour = blue, linewidth = 0.75) +
  annotate("segment", x = 29, xend = 29, y = 46, yend = 58,
           colour = blue, linewidth = 0.75) +
  annotate("segment", x = 29, xend = 34, y = 58, yend = 58,
           colour = blue, linewidth = 0.75,
           arrow = arrow(length = unit(1.8, "mm"), type = "closed")) +
  annotate("segment", x = 55, xend = 62, y = 61, yend = 61,
           colour = ink, linewidth = 0.75,
           arrow = arrow(length = unit(1.8, "mm"), type = "closed")) +
  annotate("segment", x = 44.5, xend = 44.5, y = 41, yend = 50,
           colour = "#777777", linewidth = 0.65,
           arrow = arrow(length = unit(1.7, "mm"), type = "closed")) +
  annotate("segment", x = 78, xend = 83, y = 61, yend = 61,
           colour = ink, linewidth = 0.58) +
  annotate("segment", x = 83, xend = 83, y = 32.5, yend = 77.5,
           colour = ink, linewidth = 0.58) +
  annotate("segment", x = rep(83, 4), xend = rep(86, 4),
           y = c(77.5, 62.5, 47.5, 32.5), yend = c(77.5, 62.5, 47.5, 32.5),
           colour = ink, linewidth = 0.58,
           arrow = arrow(length = unit(1.6, "mm"), type = "closed")) +

  annotate("text", x = 3, y = 19.5, label = "Controlled case families", hjust = 0,
           size = 2.45, fontface = "bold", colour = ink) +
  box_layer(3, 25, 4, 16, "#F3F8FF", blue, 0.55) +
  box_layer(28, 50, 4, 16, "#FFF5F5", red, 0.55) +
  box_layer(53, 75, 4, 16, "#F3F8FF", blue, 0.55) +
  box_layer(78, 99, 4, 16, "#FFF5F5", red, 0.55) +
  annotate("text", x = c(14, 39, 64, 88.5), y = 12,
           label = c("35 transport\ntrajectories", "18 model-form\ntests",
                     "6 equal-volume\ncases", "5 size-loading\ncases"),
           size = 1.85, fontface = "bold") +
  annotate("text", x = c(14, 39, 64, 88.5), y = 7,
           label = c("25 + 6 + 4", "9 single + 9 paired",
                     "3 beds x 2 sizes", "loading trajectory"),
           size = 1.9, colour = "#4A4A4A") +
  coord_cartesian(xlim = c(0, 103), ylim = c(0, 96), clip = "off") +
  labs(tag = "(b)", title = "Controlled simulation blocks and physical outputs") +
  theme_void(base_family = paper1_font_family) +
  theme(plot.title = element_text(size = 8.2, face = "bold", hjust = 0.5),
        plot.tag = element_text(size = 8.5, face = "bold"),
        plot.margin = margin(3, 2, 2, 2, unit = "mm"))

overview <- p_domain + p_design + plot_layout(widths = c(0.82, 1.38))
stem <- file.path(out_dir, "paper1_methods_overview")
paper1_export(overview, stem, 183, 92)

design_source <- data.frame(
  block = c("baseline transport", "packing transfer", "release stochasticity",
            "long observation", "single-factor model form", "paired-factor model form",
            "equal-volume CT", "size-loading CT"),
  trajectory_count = c(25, 6, 4, 0, 9, 9, 6, 5),
  note = c("5 sizes x 5 velocities", "3 states x 2 added beds",
           "4 added seeds; 5 central realizations total", "3 existing trajectories extended",
           "3 replacements x 3 states", "3 pairwise combinations x 3 states",
           "3 beds x 2 sizes", "five completed loading states")
)
write.csv(design_source, file.path(out_dir, "paper1_methods_overview_source.csv"), row.names = FALSE)
write_json(list(status = "complete", backend = "R_only", panel_count = 2,
                schematic_not_to_scale = TRUE, width_mm = 183, height_mm = 92),
           file.path(out_dir, "paper1_methods_overview_figure.json"),
           pretty = TRUE, auto_unbox = TRUE)
message(stem)
