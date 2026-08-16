#!/usr/bin/env Rscript
# Render the nine-panel terminal model-form figure from completed CSV evidence.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
  library(svglite)
  library(ragg)
  library(jsonlite)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "paper1_figure_style.R"))

parse_args <- function(values) {
  if (length(values) %% 2L != 0L) stop("arguments must be --name value pairs")
  keys <- sub("^--", "", values[seq(1L, length(values), 2L)])
  vals <- values[seq(2L, length(values), 2L)]
  setNames(as.list(vals), gsub("-", "_", keys, fixed = TRUE))
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
required_args <- c(
  "finite_terms", "vector_terms", "dynamic_motion",
  "finite_paired", "vector_paired", "dynamic_paired",
  "finite_landmark", "vector_landmark", "dynamic_landmark", "out"
)
missing_args <- setdiff(required_args, names(args))
if (length(missing_args)) stop("missing arguments: ", paste(missing_args, collapse = ", "))

read_csv_checked <- function(path, columns, rows, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " file is missing")
  frame <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  missing <- setdiff(columns, names(frame))
  if (length(missing) || nrow(frame) != rows) {
    stop(label, " lacks the complete schema; missing=", paste(missing, collapse = ","),
         "; rows=", nrow(frame))
  }
  frame
}

sha256 <- function(path) {
  output <- system2("shasum", c("-a", "256", shQuote(normalizePath(path))), stdout = TRUE)
  sub("[[:space:]].*$", "", output[[1]])
}

condition_key <- function(frame) sprintf("%.12g|%.12g", frame$df_over_dp, frame$gas_velocity_m_s)
condition_label <- function(frame) sprintf("%g, %g", frame$df_over_dp, frame$gas_velocity_m_s)
sort_conditions <- function(frame) frame[order(frame$df_over_dp, frame$gas_velocity_m_s), , drop = FALSE]
expected_roles <- c("low_drive_large_fine", "central_parameter_point", "high_drive_small_fine")
hex64 <- "^[0-9a-f]{64}$"

require_conditions <- function(frame, label, expected = NULL) {
  keys <- unique(condition_key(frame))
  if (length(keys) != 3L) stop(label, " must contain exactly three conditions")
  if (!is.null(expected) && !setequal(keys, expected)) stop(label, " condition set differs")
  keys
}

require_pairing <- function(frame, label) {
  flags <- tolower(trimws(as.character(frame$particle_id_sets_identical)))
  ref <- tolower(as.character(frame$reference_particle_id_sha256))
  alt <- tolower(as.character(frame$alternative_particle_id_sha256))
  if (!all(flags == "true") || !all(grepl(hex64, ref)) || !all(grepl(hex64, alt)) ||
      !all(ref == alt)) stop(label, " does not prove exact particle-ID pairing")
}

paired_columns <- c(
  "df_over_dp", "gas_velocity_m_s", "predeclared_role", "delta_event_fraction",
  "relative_rmst_change", "relative_rmst_change_lower_endpoint",
  "relative_rmst_change_upper_endpoint", "max_abs_relative_rmst_change",
  "particle_id_sets_identical", "reference_particle_id_sha256",
  "alternative_particle_id_sha256"
)
landmark_columns <- c(
  "df_over_dp", "gas_velocity_m_s", "predeclared_role", "reference_label",
  "alternative_label", "landmark_target_age_s", "landmark_observed_age_s", "metric",
  "paired_particle_count", "particle_id_sets_identical", "reference_particle_id_sha256",
  "alternative_particle_id_sha256", "observed", "ci95_lower", "ci95_upper",
  "mean_observed", "mean_ci95_lower", "mean_ci95_upper"
)

finite_terms <- read_csv_checked(args$finite_terms, c(
  "df_over_dp", "gas_velocity_m_s", "correction_in_bed_q10",
  "correction_in_bed_median", "correction_in_bed_q90"), 3L, "finite-Re terms")
vector_terms <- read_csv_checked(args$vector_terms, c(
  "df_over_dp", "gas_velocity_m_s", "transverse_to_axial_drag_in_bed_q10",
  "transverse_to_axial_drag_in_bed_median", "transverse_to_axial_drag_in_bed_q90"),
  3L, "vector-drag terms")
motion <- read_csv_checked(args$dynamic_motion, c(
  "df_over_dp", "gas_velocity_m_s", "bed_q95_displacement_over_dp",
  "bed_max_displacement_over_dp"), 3L, "dynamic-bed motion")
paired <- list(
  read_csv_checked(args$finite_paired, paired_columns, 3L, "finite-Re paired"),
  read_csv_checked(args$vector_paired, paired_columns, 3L, "vector paired"),
  read_csv_checked(args$dynamic_paired, paired_columns, 3L, "dynamic-bed paired")
)
landmarks <- list(
  read_csv_checked(args$finite_landmark, landmark_columns, 21L, "finite-Re landmarks"),
  read_csv_checked(args$vector_landmark, landmark_columns, 21L, "vector landmarks"),
  read_csv_checked(args$dynamic_landmark, landmark_columns, 21L, "dynamic-bed landmarks")
)
models <- c("Finite-Re drag", "Full-vector drag", "Dynamic bed")
model_colours <- c(
  "Finite-Re drag" = "#E54747",
  "Full-vector drag" = "#1479FF",
  "Dynamic bed" = "#111111"
)
model_shapes <- c("Finite-Re drag" = 21, "Full-vector drag" = 22, "Dynamic bed" = 24)
model_lines <- c("Finite-Re drag" = "solid", "Full-vector drag" = "dashed",
                 "Dynamic bed" = "dotdash")

expected_conditions <- require_conditions(finite_terms, "finite-Re terms")
for (item in list(vector_terms, motion, paired[[1]], paired[[2]], paired[[3]],
                  landmarks[[1]], landmarks[[2]], landmarks[[3]])) {
  require_conditions(item, "model-form input", expected_conditions)
}
for (i in seq_along(paired)) {
  frame <- paired[[i]]
  if (!setequal(frame$predeclared_role, expected_roles)) stop(models[[i]], " roles differ")
  require_pairing(frame, models[[i]])
  horizon_cols <- grep("^comparison_horizon_s($|_)", names(frame), value = TRUE)
  if (!length(horizon_cols) || any(vapply(horizon_cols, function(x)
      any(abs(as.numeric(frame[[x]]) - 0.04) > 1e-12), logical(1)))) {
    stop(models[[i]], " is not evaluated at the common 0.04 s horizon")
  }
  bound <- pmax(abs(frame$relative_rmst_change_lower_endpoint),
                abs(frame$relative_rmst_change_upper_endpoint))
  if (any(abs(bound - frame$max_abs_relative_rmst_change) > 1e-12)) {
    stop(models[[i]], " RMST endpoint bound does not close")
  }
}
expected_labels <- list(c("Axial Stokes", "Schiller--Naumann"),
                        c("Axial Stokes", "Full-vector Stokes"),
                        c("Frozen bed", "Dynamic bed"))
age_reference <- NULL
for (i in seq_along(landmarks)) {
  frame <- landmarks[[i]]
  if (!setequal(frame$predeclared_role, expected_roles) ||
      !all(frame$paired_particle_count == 3000L)) stop(models[[i]], " landmark design differs")
  require_pairing(frame, paste(models[[i]], "landmarks"))
  if (!setequal(frame$reference_label, expected_labels[[i]][1]) ||
      !setequal(frame$alternative_label, expected_labels[[i]][2])) stop(models[[i]], " labels differ")
  ages <- unique(frame[c("df_over_dp", "gas_velocity_m_s", "landmark_target_age_s",
                         "landmark_observed_age_s")])
  ages <- ages[order(ages$df_over_dp, ages$gas_velocity_m_s), ]
  if (nrow(ages) != 3L) stop(models[[i]], " landmark ages differ within condition")
  if (is.null(age_reference)) age_reference <- ages else if (!isTRUE(all.equal(
      unname(as.matrix(ages)), unname(as.matrix(age_reference)), tolerance = 1e-12))) {
    stop(models[[i]], " does not use the common landmark ages")
  }
}

theme_paper <- paper1_theme()

prepare_condition <- function(frame) {
  frame <- sort_conditions(frame)
  frame$condition <- factor(condition_label(frame), levels = condition_label(frame))
  frame
}
errorbar_panel <- function(frame, median, low, high, ylabel, colour, shape) {
  frame <- prepare_condition(frame)
  ggplot(frame, aes(condition, .data[[median]])) +
    geom_errorbar(aes(ymin = .data[[low]], ymax = .data[[high]]), width = 0.12,
                  colour = colour, linewidth = 0.70) +
    geom_point(shape = shape, colour = colour, fill = "white", size = 2.1, stroke = 0.90) +
    labs(x = expression((d[f]/d[p]*","~u[g]~"[m s"^{-1}*"]")), y = ylabel) + theme_paper
}

p1 <- errorbar_panel(finite_terms, "correction_in_bed_median", "correction_in_bed_q10",
  "correction_in_bed_q90", "Schiller–Naumann correction", "#E54747", 21) +
  geom_hline(yintercept = 1, colour = "#7B8491", linetype = "dotted", linewidth = 0.64)
p2 <- errorbar_panel(vector_terms, "transverse_to_axial_drag_in_bed_median",
  "transverse_to_axial_drag_in_bed_q10", "transverse_to_axial_drag_in_bed_q90",
  expression("Drag-component ratio, "*F[perp]/abs(F[x])), "#1479FF", 22)

motion <- prepare_condition(motion)
motion_long <- rbind(
  data.frame(condition = motion$condition, series = "95th percentile",
             value = motion$bed_q95_displacement_over_dp),
  data.frame(condition = motion$condition, series = "Maximum",
             value = motion$bed_max_displacement_over_dp)
)
p3 <- ggplot(motion_long, aes(condition, value, colour = series, shape = series,
                              linetype = series, group = series)) +
  geom_line(linewidth = 0.85) + geom_point(size = 2, fill = "white", stroke = 0.85) +
  scale_y_log10() + scale_colour_manual(values = c("95th percentile" = "#1479FF",
    "Maximum" = "#111111")) + scale_shape_manual(values = c(21, 24)) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  labs(x = expression((d[f]/d[p]*","~u[g]~"[m s"^{-1}*"]")),
       y = expression("Bed displacement, "*Delta/d[p])) + theme_paper +
  theme(legend.position = "top", legend.text = element_text(size = 7))

paired_long <- bind_rows(lapply(seq_along(paired), function(i) {
  x <- prepare_condition(paired[[i]]); x$model <- models[[i]]; x
}))
paired_long$model <- factor(paired_long$model, levels = models)
paired_scales <- list(scale_colour_manual(values = model_colours),
  scale_shape_manual(values = model_shapes), scale_linetype_manual(values = model_lines))
p4 <- ggplot(paired_long, aes(condition, delta_event_fraction, colour = model,
  shape = model, linetype = model, group = model)) + geom_hline(yintercept = c(-0.05, 0.05),
  colour = "#7B8491", linetype = "dotted", linewidth = 0.64) + geom_hline(yintercept = 0,
  colour = "#4A4A4A", linewidth = 0.4) + geom_line(linewidth = 0.85) +
  geom_point(size = 2, fill = "white", stroke = 0.85) + paired_scales +
  labs(x = expression((d[f]/d[p]*","~u[g]~"[m s"^{-1}*"]")), y = "Change in BTC") +
  theme_paper + theme(legend.position = "top", legend.text = element_text(size = 7))
p5 <- ggplot(paired_long, aes(condition, 100 * relative_rmst_change, colour = model,
  shape = model, linetype = model, group = model)) + geom_hline(yintercept = c(-15, 15),
  colour = "#7B8491", linetype = "dotted", linewidth = 0.64) + geom_hline(yintercept = 0,
  colour = "#4A4A4A", linewidth = 0.4) + geom_line(linewidth = 0.85) +
  geom_point(size = 2, fill = "white", stroke = 0.85) + paired_scales +
  labs(x = expression((d[f]/d[p]*","~u[g]~"[m s"^{-1}*"]")),
       y = "Relative RMST change (%)") + theme_paper + theme(legend.position = "none")
p6 <- ggplot(paired_long, aes(delta_event_fraction, 100 * relative_rmst_change,
  colour = model, shape = model)) + geom_vline(xintercept = c(-0.05, 0.05), colour = "#7B8491",
  linetype = "dotted", linewidth = 0.64) + geom_hline(yintercept = c(-15, 15),
  colour = "#7B8491", linetype = "dotted", linewidth = 0.64) +
  geom_point(size = 2.2, fill = "white", stroke = 0.90) + paired_scales[1:2] +
  labs(x = "Change in BTC", y = "Relative RMST change (%)") + theme_paper +
  theme(legend.position = "none")

landmark_long <- bind_rows(lapply(seq_along(landmarks), function(i) {
  x <- landmarks[[i]]; x$model <- models[[i]]; x$condition <- factor(condition_label(x),
    levels = condition_label(prepare_condition(unique(x[c("df_over_dp", "gas_velocity_m_s")])))); x
}))
landmark_long$model <- factor(landmark_long$model, levels = models)
landmark_panel <- function(metric_name, value_name, low_name, high_name, scale_value, ylabel) {
  frame <- landmark_long[landmark_long$metric == metric_name, ]
  if (nrow(frame) != 9L) stop("landmark panel lacks nine values: ", metric_name)
  dodge <- position_dodge(width = 0.55)
  ggplot(frame, aes(condition, scale_value * .data[[value_name]], colour = model, shape = model,
                    group = model)) + geom_hline(yintercept = 0, colour = "#4A4A4A", linewidth = 0.4) +
    geom_errorbar(aes(ymin = scale_value * .data[[low_name]],
                      ymax = scale_value * .data[[high_name]]), position = dodge,
                  width = 0.12, linewidth = 0.64) +
    geom_point(position = dodge, size = 2, fill = "white", stroke = 0.85) +
    scale_colour_manual(values = model_colours) + scale_shape_manual(values = model_shapes) +
    labs(x = expression((d[f]/d[p]*","~u[g]~"[m s"^{-1}*"]")), y = ylabel) + theme_paper
}
p7 <- landmark_panel("landmark_net_axial_displacement_m", "observed", "ci95_lower",
  "ci95_upper", 1000, "Axial-advance difference (mm)") +
  theme(legend.position = "top", legend.text = element_text(size = 7))
p8 <- landmark_panel("landmark_sampled_transverse_to_axial_path", "observed", "ci95_lower",
  "ci95_upper", 1, "Path-ratio difference") + theme(legend.position = "none")
p9 <- landmark_panel("landmark_sampled_bed_proximity_fraction", "mean_observed",
  "mean_ci95_lower", "mean_ci95_upper", 100, "Bed-proximity difference (percentage points)") +
  theme(legend.position = "none")

figure <- (p1 + p2 + p3) / (p4 + p5 + p6) / (p7 + p8 + p9) +
  plot_annotation(tag_levels = "a") & theme(plot.tag = element_text(face = "bold", size = 8))
out_dir <- normalizePath(args$out, mustWork = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
base <- file.path(out_dir, "terminal_model_form_sensitivity")
width_mm <- 183; height_mm <- 176
paper1_export(figure, base, width_mm, height_mm)

# Main-text subset: retain the direct transport-response decision while the
# complete nine-panel diagnostic remains available in the Supplementary
# Information.  The shallower layout preserves an 8 pt sans-serif scale after
# full-width journal placement.
response_axis <- theme(
  axis.text.x = element_text(angle = 20, hjust = 1, size = 7.3),
  plot.tag = element_text(face = "bold", size = 9.2)
)
q4 <- p4 + paper1_theme(base_size = 8.4) + response_axis +
  theme(legend.position = "top", legend.text = element_text(size = 7.5))
q5 <- p5 + paper1_theme(base_size = 8.4) + response_axis +
  theme(legend.position = "none")
q6 <- p6 + paper1_theme(base_size = 8.4) +
  theme(legend.position = "none", plot.tag = element_text(face = "bold", size = 9.2))
response_figure <- (q4 + q5 + q6) + plot_annotation(tag_levels = "a")
response_base <- file.path(out_dir, "terminal_model_form_response_main")
paper1_export(response_figure, response_base, 183, 72)

input_paths <- unlist(args[setdiff(required_args, "out")], use.names = TRUE)
formats <- c("pdf", "svg", "eps", "tiff", "png")
all_btc <- unlist(lapply(paired, function(x) x$delta_event_fraction))
all_rmst <- unlist(lapply(paired, function(x) x$relative_rmst_change))
all_bounds <- unlist(lapply(paired, function(x) x$max_abs_relative_rmst_change))
metadata <- list(
  status = "complete", backend = "R_only", panel_count = 9L,
  common_age_mechanism_panel_count = 3L,
  common_age_mechanism_metrics = c("landmark_net_axial_displacement_m",
    "landmark_sampled_transverse_to_axial_path", "landmark_sampled_bed_proximity_fraction"),
  physical_size_mm = c(width = width_mm, height = height_mm),
  export_formats = formats,
  input_sha256 = setNames(lapply(names(input_paths), function(name) list(
    path = normalizePath(input_paths[[name]]), sha256 = sha256(input_paths[[name]]))),
    names(input_paths)),
  output_sha256 = setNames(lapply(formats, function(x) sha256(paste0(base, ".", x))), formats),
  max_abs_delta_btc = max(abs(all_btc)),
  max_abs_relative_rmst_change_point_estimate = max(abs(all_rmst)),
  max_abs_relative_rmst_change_endpoint_bound = max(all_bounds),
  max_q95_bed_displacement_over_dp = max(motion$bed_q95_displacement_over_dp),
  max_bed_displacement_over_dp = max(motion$bed_max_displacement_over_dp)
)
write_json(metadata, paste0(base, ".json"), pretty = TRUE, auto_unbox = TRUE, digits = 16)
writeLines(c("status=complete_terminal_model_form_R", "backend=R_only", "panel_count=9",
  "main_response_panel_count=3", "exports=pdf_svg_eps_tiff600_png300",
  "image_adjustments=none_pure_quantitative_plot"),
  paste0(base, "_r_figure_qa.txt"))
cat("R_TERMINAL_MODEL_FORM_COMPLETE panels=9 backend=R_only\n")
