#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(svglite)
  library(ragg)
  library(scales)
})

args <- commandArgs(trailingOnly = TRUE)
input_csv <- if (length(args) >= 1) args[[1]] else file.path(
  "results", "partial", "high_loading_ct_temporal_scan_20260801",
  "interim_high_loading_ct_temporal_scan.csv"
)
out_dir <- if (length(args) >= 2) args[[2]] else file.path(
  "results", "partial", "high_loading_ct_temporal_scan_20260801", "figure"
)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

required_packages <- c("ggplot2", "patchwork", "dplyr", "svglite", "ragg", "scales")
missing_packages <- required_packages[!vapply(
  required_packages, requireNamespace, logical(1), quietly = TRUE
)]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

raw <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
required_columns <- c(
  "case_id", "source_timestep", "physical_time_s",
  "source_frame_fine_particle_count", "void_fraction_loss_phase_median",
  "void_fraction_loss_phase_min", "void_fraction_loss_phase_max",
  "euler_grid_phase_stable", "interface_grid_phase_stable"
)
missing_columns <- setdiff(required_columns, names(raw))
if (length(missing_columns) > 0) {
  stop("Missing source columns: ", paste(missing_columns, collapse = ", "))
}

df <- raw |>
  filter(grepl("df0p1", case_id, fixed = TRUE)) |>
  arrange(source_timestep) |>
  mutate(
    time_ms = physical_time_s * 1e3,
    loss_median_scaled = void_fraction_loss_phase_median * 1e4,
    loss_min_scaled = void_fraction_loss_phase_min * 1e4,
    loss_max_scaled = void_fraction_loss_phase_max * 1e4,
    euler_grid_phase_stable = as.logical(euler_grid_phase_stable),
    interface_grid_phase_stable = as.logical(interface_grid_phase_stable)
  )

if (nrow(df) != 58) {
  stop("Expected the fixed 58-frame df0.1 interim sequence; found ", nrow(df))
}
if (df$source_timestep[[1]] != 0 || df$source_timestep[[58]] != 14250000) {
  stop("Unexpected df0.1 interim timestep extent")
}
if (!all(diff(df$source_timestep) == 250000)) {
  stop("The df0.1 interim sequence is not uniformly spaced at 250,000 steps")
}
if (any(!is.finite(df$loss_median_scaled)) || any(df$loss_min_scaled < -1e-11)) {
  stop("Invalid void-fraction loss values")
}

first_positive_index <- which(df$void_fraction_loss_phase_min > 0)[[1]]
first_positive <- df[first_positive_index, , drop = FALSE]

stability <- bind_rows(
  df |>
    transmute(
      time_ms,
      metric = "Interface exponent",
      stable = interface_grid_phase_stable
    ),
  df |>
    transmute(
      time_ms,
      metric = "Euler characteristic",
      stable = euler_grid_phase_stable
    )
) |>
  mutate(
    metric = factor(metric, levels = c("Euler characteristic", "Interface exponent")),
    state = factor(
      ifelse(stable, "Stable", "Phase-sensitive"),
      levels = c("Stable", "Phase-sensitive")
    )
  )

palette <- c(
  ink = "#252525",
  muted = "#6F7478",
  signal = "#238B8E",
  ribbon = "#BFE3DF",
  stable = "#4575B4",
  sensitive = "#D97757",
  guide = "#A85D45"
)

theme_paper <- function(base_size = 7, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks.length = grid::unit(1.5, "mm"),
      axis.title = element_text(size = 7.2, colour = palette[["ink"]]),
      axis.text = element_text(size = 6.5, colour = palette[["ink"]]),
      plot.title = element_text(size = 8.2, face = "bold", colour = palette[["ink"]]),
      plot.subtitle = element_text(size = 6.6, colour = palette[["muted"]], margin = margin(b = 4)),
      plot.caption = element_text(size = 5.8, colour = palette[["muted"]], hjust = 0),
      plot.tag = element_text(size = 8, face = "bold", colour = palette[["ink"]]),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_text(size = 6.2),
      legend.key.width = grid::unit(5, "mm"),
      legend.spacing.x = grid::unit(1.5, "mm"),
      panel.grid = element_blank(),
      plot.margin = margin(5, 6, 4, 5)
    )
}

x_breaks <- seq(0, 60, by = 10)
y_upper <- max(df$loss_max_scaled) * 1.12

p_a <- ggplot(df, aes(x = time_ms)) +
  geom_ribbon(
    aes(ymin = loss_min_scaled, ymax = loss_max_scaled),
    fill = palette[["ribbon"]], colour = NA
  ) +
  geom_line(
    aes(y = loss_median_scaled),
    colour = palette[["signal"]], linewidth = 0.72, lineend = "round"
  ) +
  geom_point(
    aes(y = loss_median_scaled),
    colour = palette[["signal"]], fill = "white", shape = 21,
    stroke = 0.35, size = 1.25
  ) +
  geom_vline(
    xintercept = first_positive$time_ms,
    colour = palette[["guide"]], linewidth = 0.4, linetype = "22"
  ) +
  annotate(
    "point",
    x = first_positive$time_ms,
    y = first_positive$loss_median_scaled,
    shape = 21, size = 2.1, stroke = 0.6,
    fill = "white", colour = palette[["guide"]]
  ) +
  annotate(
    "text",
    x = first_positive$time_ms + 1.2,
    y = y_upper * 0.23,
    label = "First saved frame with\npositive phase-envelope minimum\n20 ms; 10,000 fines",
    hjust = 0, vjust = 0, size = 2.15, lineheight = 0.95,
    colour = palette[["guide"]], family = "Helvetica"
  ) +
  annotate(
    "text",
    x = 57,
    y = y_upper,
    label = "INTERIM - NOT TERMINAL EVIDENCE",
    hjust = 1, vjust = 1, size = 2.15, fontface = "bold",
    colour = palette[["guide"]], family = "Helvetica"
  ) +
  scale_x_continuous(
    limits = c(0, 57.5), breaks = x_breaks,
    expand = expansion(mult = c(0.005, 0.01))
  ) +
  scale_y_continuous(
    limits = c(0, y_upper),
    expand = expansion(mult = c(0, 0.02))
  ) +
  labs(
    title = "Preterminal numerical-CT response at saved-frame resolution",
    subtitle = "df/dp = 0.10; 58 frames at 1 ms spacing; n = 9 fixed grid origins per frame",
    x = NULL,
    y = expression(paste("Void-fraction loss (", "×", 10^{-4}, ")")),
    caption = "Line: nine-phase median; shaded band: phase minimum-maximum (not a confidence interval)."
  ) +
  theme_paper()

p_b <- ggplot(stability, aes(x = time_ms, y = metric)) +
  geom_hline(
    yintercept = c(1, 2), colour = "#E2E2E2", linewidth = 0.35
  ) +
  geom_point(
    aes(colour = state, shape = state),
    size = 1.75, stroke = 0.55
  ) +
  scale_colour_manual(
    values = c("Stable" = palette[["stable"]], "Phase-sensitive" = palette[["sensitive"]])
  ) +
  scale_shape_manual(values = c("Stable" = 16, "Phase-sensitive" = 4)) +
  scale_x_continuous(
    limits = c(0, 57.5), breaks = x_breaks,
    expand = expansion(mult = c(0.005, 0.01))
  ) +
  scale_y_discrete(drop = FALSE) +
  labs(
    x = "Physical time (ms)",
    y = NULL,
    caption = "Flags test sensitivity to grid origin; they do not represent physical uncertainty."
  ) +
  theme_paper() +
  theme(
    axis.line.y = element_blank(),
    axis.ticks.y = element_blank(),
    legend.position = "bottom"
  )

figure <- (p_a / p_b) +
  plot_layout(heights = c(2.25, 1), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom")

base <- file.path(out_dir, "interim_high_loading_ct_temporal_diagnostic")
width_in <- 183 / 25.4
height_in <- 112 / 25.4

svglite::svglite(paste0(base, ".svg"), width = width_in, height = height_in)
print(figure)
dev.off()

grDevices::cairo_pdf(
  paste0(base, ".pdf"), width = width_in, height = height_in,
  family = "Helvetica", onefile = TRUE
)
print(figure)
dev.off()

ragg::agg_tiff(
  paste0(base, ".tiff"), width = width_in, height = height_in,
  units = "in", res = 600, background = "white", compression = "lzw"
)
print(figure)
dev.off()

ragg::agg_png(
  paste0(base, ".png"), width = width_in, height = height_in,
  units = "in", res = 300, background = "white"
)
print(figure)
dev.off()

source_columns <- c(
  "case_id", "source_timestep", "physical_time_s",
  "source_frame_fine_particle_count", "void_fraction_loss_phase_median",
  "void_fraction_loss_phase_min", "void_fraction_loss_phase_max",
  "void_fraction_loss_phase_span", "euler_grid_phase_stable",
  "interface_grid_phase_stable", "grid_phase_decision",
  "topology_json_sha256", "grid_phase_json_sha256", "grid_phase_csv_sha256"
)
write.csv(
  df[, source_columns],
  file.path(out_dir, "interim_high_loading_ct_temporal_diagnostic_source_data.csv"),
  row.names = FALSE, quote = TRUE
)

qa_lines <- c(
  "status=interim_preterminal_diagnostic_not_terminal_evidence",
  "backend=R_only",
  "archetype=quantitative_hero_plus_numerical_stability",
  "final_size_mm=183x112",
  "frame_count=58",
  "grid_origin_count_per_frame=9",
  "center=nine_phase_median",
  "interval=nine_phase_minimum_to_maximum_not_confidence_interval",
  "inferential_test=none",
  "df0p2_excluded=processed_timestep_gaps_remain",
  "raster_image_adjustments=none_pure_quantitative_vector_plot",
  "exports=svg_pdf_tiff600_png300",
  paste0("source_csv=", normalizePath(input_csv, winslash = "/", mustWork = TRUE))
)
writeLines(
  qa_lines,
  file.path(out_dir, "interim_high_loading_ct_temporal_diagnostic_qa.txt")
)

cat(
  sprintf(
    "FIGURE_COMPLETE frames=%d first_positive_step=%d interface_trailing_start=%d output=%s\n",
    nrow(df), first_positive$source_timestep, 6000000, normalizePath(out_dir)
  )
)
