#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(3L, 4L)) {
  stop(paste(
    "Usage: render_geometry_transport_interplay.R",
    "ALL_CASES_CSV SUMMARY_JSON OUT_DIR [preterminal|terminal]"
  ))
}
input_csv <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
summary_json <- normalizePath(args[[2]], winslash = "/", mustWork = TRUE)
out_dir <- args[[3]]
mode <- if (length(args) == 4L) args[[4]] else "terminal"
if (!mode %in% c("preterminal", "terminal")) {
  stop("mode must be preterminal or terminal")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

required <- c(
  "run_id", "df_over_dp", "debris_total_number",
  "intended_fine_to_bed_solid_volume_ratio",
  "achieved_fine_to_bed_solid_volume_ratio", "insertion_completion_fraction",
  "inlet_accessible_bulk_volume_fraction", "bulk_face_passable_fraction",
  "inlet_to_outlet_connected", "in_bed_centre_fraction_of_inserted",
  "max_local_porosity_loss", "connectivity_loss",
  "kozeny_carman_viscous_resistance_increase"
)
raw <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
missing <- setdiff(required, names(raw))
if (length(missing)) stop("Missing K5 columns: ", paste(missing, collapse = ", "))
numeric_required <- setdiff(required, c("run_id", "inlet_to_outlet_connected"))
numeric_values <- as.matrix(data.frame(lapply(raw[, numeric_required], as.numeric)))
if (any(!is.finite(numeric_values)) || any(is.na(raw$inlet_to_outlet_connected))) {
  stop("K5 table contains non-finite numerical values")
}
summary <- fromJSON(summary_json, simplifyVector = FALSE)

expected <- data.frame(
  df_over_dp = c(0.10, 0.10, 0.20, 0.20, 0.20),
  debris_total_number = c(3000L, 30000L, 3000L, 10000L, 30000L)
)
observed <- raw |>
  transmute(
    df_over_dp = round(as.numeric(df_over_dp), 10),
    debris_total_number = as.integer(debris_total_number)
  ) |>
  arrange(df_over_dp, debris_total_number)
expected <- expected |> arrange(df_over_dp, debris_total_number)
near_matched <- raw |>
  filter(
    (abs(df_over_dp - 0.10) < 1e-12 & debris_total_number == 30000L) |
    (abs(df_over_dp - 0.20) < 1e-12 & debris_total_number == 3000L)
  ) |>
  arrange(df_over_dp)
relative_difference <- function(values) {
  if (length(values) != 2L || any(!is.finite(values)) || any(values <= 0)) {
    return(Inf)
  }
  abs(values[[1]] - values[[2]]) / mean(values)
}
intended_near_match_difference <- relative_difference(
  near_matched$intended_fine_to_bed_solid_volume_ratio
)
achieved_near_match_difference <- relative_difference(
  near_matched$achieved_fine_to_bed_solid_volume_ratio
)
summary_near_ids <- sort(c(
  summary$near_matched_solid_loading_pair$case_a$run_id,
  summary$near_matched_solid_loading_pair$case_b$run_id
))
source_near_ids <- sort(near_matched$run_id)
near_match_ok <- nrow(near_matched) == 2L &&
  intended_near_match_difference <= 0.25 + 1e-12 &&
  achieved_near_match_difference <= 0.25 + 1e-12 &&
  all(abs(near_matched$insertion_completion_fraction - 1) <= 1e-12) &&
  identical(summary_near_ids, source_near_ids)

equal_count <- raw |>
  filter(debris_total_number == 3000L) |>
  arrange(df_over_dp)
relative_change_pair <- function(values) {
  if (length(values) != 2L || any(!is.finite(values)) || values[[1L]] == 0) {
    return(NA_real_)
  }
  values[[2L]] / values[[1L]] - 1
}
direction_label <- function(value) {
  if (!is.finite(value)) "invalid" else
    if (abs(value) <= 1e-12) "unchanged" else
      if (value > 0) "increase" else "decrease"
}
static_change <- relative_change_pair(
  equal_count$inlet_accessible_bulk_volume_fraction
)
realized_change <- relative_change_pair(
  equal_count$in_bed_centre_fraction_of_inserted
)
static_direction <- direction_label(static_change)
realized_direction <- direction_label(realized_change)
equal_classification <- if (
  "invalid" %in% c(static_direction, realized_direction)
) "invalid" else if (
  "unchanged" %in% c(static_direction, realized_direction)
) "one_or_both_unchanged" else if (
  static_direction != realized_direction
) "opposite_directions" else if (
  abs(realized_change) > abs(static_change) + 1e-12
) "same_direction_realized_stronger" else
  "same_direction_realized_not_stronger"
recorded_equal <- summary$equal_count_direction
recorded_ratio <- suppressWarnings(as.numeric(
  recorded_equal$absolute_realized_to_static_change_ratio
))
expected_ratio <- if (abs(static_change) <= 1e-12) NA_real_ else
  abs(realized_change) / abs(static_change)
equal_count_direction_ok <- nrow(equal_count) == 2L &&
  identical(recorded_equal$classification, equal_classification) &&
  identical(recorded_equal$static_direction, static_direction) &&
  identical(recorded_equal$realized_direction, realized_direction) &&
  ((is.na(expected_ratio) && is.null(
    recorded_equal$absolute_realized_to_static_change_ratio
  )) || (is.finite(recorded_ratio) &&
    abs(recorded_ratio - expected_ratio) <= 1e-12))
equal_count_caption <- switch(
  equal_classification,
  same_direction_realized_stronger = paste(
    "Equal-count pair: realized fractional size separation exceeds",
    "the static-access change."
  ),
  same_direction_realized_not_stronger = paste(
    "Equal-count pair: realized fractional size separation does not exceed",
    "the static-access change."
  ),
  opposite_directions = paste(
    "Equal-count pair: static access and realized occupation change",
    "in opposite directions."
  ),
  one_or_both_unchanged = paste(
    "Equal-count pair: at least one response is unchanged within tolerance."
  ),
  "Equal-count direction is invalid."
)

loading_metrics <- c(
  "in_bed_centre_fraction_of_inserted",
  "max_local_porosity_loss",
  "connectivity_loss",
  "kozeny_carman_viscous_resistance_increase"
)
expected_counts <- list(
  "0.10" = c(3000L, 30000L),
  "0.20" = c(3000L, 10000L, 30000L)
)
numeric_equal <- function(recorded, expected_values, tolerance = 1e-12) {
  observed_values <- suppressWarnings(as.numeric(unlist(recorded)))
  length(observed_values) == length(expected_values) &&
    all(is.finite(observed_values)) &&
    all(abs(observed_values - expected_values) <= tolerance)
}
direction_from_changes <- function(changes) {
  nondecreasing <- all(changes >= -1e-15)
  nonincreasing <- all(changes <= 1e-15)
  if (nondecreasing && nonincreasing) "constant" else
    if (nondecreasing) "nondecreasing" else
      if (nonincreasing) "nonincreasing" else "nonmonotonic"
}
intervals_equal <- function(recorded, counts, changes) {
  maximum <- if (length(changes)) max(abs(changes)) else 0
  indices <- which(abs(abs(changes) - maximum) <= 1e-15)
  if (!is.list(recorded) || length(recorded) != length(indices)) return(FALSE)
  all(vapply(seq_along(indices), function(position) {
    interval <- recorded[[position]]
    index <- indices[[position]]
    identical(as.integer(interval$lower_fine_particle_count), counts[[index]]) &&
      identical(as.integer(interval$upper_fine_particle_count), counts[[index + 1L]])
  }, logical(1)))
}
loading_shape_checks <- list()
loading_shape_r_results <- list()
for (size_key in names(expected_counts)) {
  counts <- expected_counts[[size_key]]
  source <- raw |>
    filter(abs(df_over_dp - as.numeric(size_key)) <= 1e-12) |>
    arrange(debris_total_number)
  recorded_size <- summary$loading_response_by_size[[size_key]]
  count_ok <- nrow(source) == length(counts) &&
    identical(as.integer(source$debris_total_number), counts) &&
    identical(as.integer(unlist(recorded_size$fine_particle_counts)), counts)
  loading_shape_checks[[paste0(size_key, "_counts")]] <- count_ok
  loading_shape_r_results[[size_key]] <- list(
    fine_particle_counts = counts,
    metrics = list()
  )
  for (metric in loading_metrics) {
    values <- as.numeric(source[[metric]])
    changes <- diff(values)
    total_absolute <- sum(abs(changes))
    maximum_absolute <- if (length(changes)) max(abs(changes)) else 0
    maximum_share <- if (total_absolute == 0) 0 else maximum_absolute / total_absolute
    recorded <- recorded_size[[metric]]
    check <- count_ok &&
      numeric_equal(recorded$values, values) &&
      numeric_equal(recorded$consecutive_changes, changes) &&
      abs(as.numeric(recorded$highest_minus_lowest_loading) -
            (values[[length(values)]] - values[[1L]])) <= 1e-12 &&
      identical(recorded$monotonic_direction, direction_from_changes(changes)) &&
      abs(as.numeric(recorded$total_absolute_consecutive_change) - total_absolute) <= 1e-12 &&
      abs(as.numeric(recorded$maximum_absolute_single_interval_change) - maximum_absolute) <= 1e-12 &&
      abs(as.numeric(recorded$maximum_single_interval_share_of_total_absolute_change) -
            maximum_share) <= 1e-12 &&
      intervals_equal(recorded$dominant_loading_intervals, counts, changes) &&
      grepl("not a fitted loading law", recorded$scope, fixed = TRUE)
    loading_shape_checks[[paste0(size_key, "_", metric)]] <- check
    loading_shape_r_results[[size_key]]$metrics[[metric]] <- list(
      values = values,
      consecutive_changes = changes,
      highest_minus_lowest_loading = values[[length(values)]] - values[[1L]],
      monotonic_direction = direction_from_changes(changes),
      total_absolute_consecutive_change = total_absolute,
      maximum_absolute_single_interval_change = maximum_absolute,
      maximum_single_interval_share_of_total_absolute_change = maximum_share,
      summary_match = isTRUE(check)
    )
  }
}
r_loading_shape_passed <- length(loading_shape_checks) == 10L &&
  all(unlist(loading_shape_checks, use.names = FALSE))
terminal_ok <- nrow(raw) == 5L && identical(observed, expected) &&
  identical(summary$status, "complete_loading_branch_geometry_transport_interplay") &&
  isTRUE(summary$loading_branch_design_complete) &&
  isTRUE(summary$near_matched_solid_loading_pair$status == "near_matched") &&
  near_match_ok &&
  equal_count_direction_ok &&
  r_loading_shape_passed &&
  isTRUE(all(as.logical(raw$inlet_to_outlet_connected)))
if (mode == "terminal" && !terminal_ok) {
  stop("Terminal K5 plot requires the exact completed five-case design")
}
if (mode == "preterminal" && nrow(raw) < 2L) {
  stop("Preterminal K5 plot requires at least two completed cases")
}

palette <- c(
  ink = "#252525", muted = "#6F7478", small = "#238B8E",
  large = "#7B6BA8", access = "#3C78A8", throat = "#D4864A",
  guide = "#B8BDC2", highlight = "#C65C45"
)
size_colours <- c("df/dp = 0.10" = palette[["small"]],
                  "df/dp = 0.20" = palette[["large"]])
size_shapes <- c("df/dp = 0.10" = 16, "df/dp = 0.20" = 17)
size_linetypes <- c("df/dp = 0.10" = "solid", "df/dp = 0.20" = "22")

theme_paper <- function(base_size = 7, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks.length = grid::unit(1.4, "mm"),
      axis.title = element_text(size = 7.1, colour = palette[["ink"]]),
      axis.text = element_text(size = 6.3, colour = palette[["ink"]]),
      plot.title = element_text(size = 8.0, face = "bold", colour = palette[["ink"]]),
      plot.subtitle = element_text(size = 6.3, colour = palette[["muted"]],
                                   margin = margin(b = 3)),
      plot.tag = element_text(size = 8.0, face = "bold"),
      legend.position = "bottom", legend.title = element_blank(),
      legend.text = element_text(size = 6.1),
      legend.key.width = grid::unit(5, "mm"),
      panel.grid = element_blank(), plot.margin = margin(4, 6, 4, 5)
    )
}

df <- raw |>
  mutate(
    size_label = factor(
      sprintf("df/dp = %.2f", df_over_dp),
      levels = names(size_colours)
    ),
    fine_count_k = debris_total_number / 1000,
    supplied_loading_pct = 100 * intended_fine_to_bed_solid_volume_ratio,
    connectivity_loss_scaled = 1e4 * connectivity_loss,
    resistance_increase_pct = 100 * kozeny_carman_viscous_resistance_increase,
    point_label = paste0(format(fine_count_k, trim = TRUE), "k"),
    point_label_hjust = case_when(
      debris_total_number == 3000L & df_over_dp < 0.15 ~ 1.25,
      TRUE ~ -0.35
    ),
    point_label_vjust = case_when(
      debris_total_number == 3000L & df_over_dp < 0.15 ~ 1.40,
      debris_total_number == 3000L & df_over_dp > 0.15 ~ -0.65,
      TRUE ~ -0.35
    )
  ) |>
  arrange(size_label, supplied_loading_pct)

static <- df |>
  group_by(size_label, df_over_dp) |>
  summarise(
    accessible = first(inlet_accessible_bulk_volume_fraction),
    passable = first(bulk_face_passable_fraction),
    accessible_span = max(inlet_accessible_bulk_volume_fraction) -
      min(inlet_accessible_bulk_volume_fraction),
    passable_span = max(bulk_face_passable_fraction) -
      min(bulk_face_passable_fraction),
    .groups = "drop"
  )
if (any(static$accessible_span > 1e-12) || any(static$passable_span > 1e-12)) {
  stop("Static geometry changed across repeated loading rows")
}
static_long <- rbind(
  data.frame(df_over_dp = static$df_over_dp,
             metric = "accessible", value = static$accessible),
  data.frame(df_over_dp = static$df_over_dp,
             metric = "passable", value = static$passable)
) |>
  mutate(metric = factor(
    metric, levels = c("accessible", "passable"),
    labels = c("Inlet-accessible pore volume", "Passable pore throats")
  ))

p_a <- ggplot(static_long, aes(df_over_dp, value, colour = metric,
                               shape = metric, linetype = metric)) +
  geom_line(linewidth = 0.90) +
  geom_point(size = 2.1, stroke = 0.80, fill = "white") +
  scale_colour_manual(values = c(
    "Inlet-accessible pore volume" = palette[["access"]],
    "Passable pore throats" = palette[["throat"]]
  )) +
  scale_shape_manual(values = c("Inlet-accessible pore volume" = 16,
                                "Passable pore throats" = 17)) +
  scale_linetype_manual(values = c("Inlet-accessible pore volume" = "solid",
                                   "Passable pore throats" = "22")) +
  scale_x_continuous(breaks = c(0.10, 0.20), limits = c(0.085, 0.215)) +
  scale_y_continuous(limits = c(0.70, 1.01), expand = expansion(mult = c(0, 0.02))) +
  labs(
    title = "Static pore access remains connected",
    subtitle = "Two size levels; loading rows are not geometric replicates",
    x = expression("Fine-particle size ratio, " * d[f] / d[p]),
    y = "Static geometric fraction"
  ) + theme_paper()

base_branch <- function(y, title, subtitle, ylab) {
  ggplot(df, aes(supplied_loading_pct, {{ y }}, colour = size_label,
                 shape = size_label, linetype = size_label, group = size_label)) +
    geom_line(linewidth = 0.92) +
    geom_point(size = 2.15, stroke = 0.72) +
    scale_colour_manual(values = size_colours) +
    scale_shape_manual(values = size_shapes) +
    scale_linetype_manual(values = size_linetypes) +
    scale_x_log10(breaks = c(0.03, 0.10, 0.24, 0.30, 0.80, 2.40),
                  labels = c("0.03", "0.10", "0.24", "0.30", "0.80", "2.40"),
                  guide = guide_axis(n.dodge = 2)) +
    labs(title = title, subtitle = subtitle,
         x = "Supplied fine/bed solid volume (%)", y = ylab) +
    theme_paper()
}

p_b <- base_branch(
  in_bed_centre_fraction_of_inserted,
  "Finite-time bed occupation",
  "Lines connect only the fixed loading points within each size",
  "Fraction of inserted fines with centres in bed"
) + scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.02)))

p_c <- base_branch(
  max_local_porosity_loss,
  "Localized pore-volume loss",
  "A descriptive loading response, not a fitted loading law",
  "Maximum local porosity loss"
) + scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08)))

p_d <- ggplot(df, aes(connectivity_loss_scaled, resistance_increase_pct,
                      colour = size_label, shape = size_label)) +
  geom_segment(
    data = df |> filter(
      (abs(df_over_dp - 0.10) < 1e-12 & debris_total_number == 30000L) |
      (abs(df_over_dp - 0.20) < 1e-12 & debris_total_number == 3000L)
    ) |> arrange(df_over_dp),
    aes(x = connectivity_loss_scaled, y = resistance_increase_pct,
        xend = lead(connectivity_loss_scaled),
        yend = lead(resistance_increase_pct)),
    colour = palette[["highlight"]], linewidth = 0.74, linetype = "22",
    na.rm = TRUE, inherit.aes = FALSE
  ) +
  geom_point(size = 2.3, stroke = 0.78, show.legend = FALSE) +
  geom_text(aes(label = point_label, hjust = point_label_hjust,
                vjust = point_label_vjust),
            size = 2.0, show.legend = FALSE) +
  scale_colour_manual(values = size_colours) +
  scale_shape_manual(values = size_shapes) +
  scale_x_continuous(expand = expansion(mult = c(0.08, 0.20))) +
  scale_y_continuous(expand = expansion(mult = c(0.08, 0.16))) +
  labs(
    title = "Connectivity and axial-porosity estimate",
    subtitle = if (mode == "terminal") {
      "Dashed link: near-matched supplied solid loading (22.2% mismatch)"
    } else {
      "Near-matched loading awaits the high-loading endpoints"
    },
    x = expression("Connected-void loss (" * 10^{-4} * ")"),
    y = "Axial-porosity-only resistance estimate (%)"
  ) + theme_paper() + guides(colour = "none", shape = "none")

figure <- (p_a | p_b) / (p_c | p_d) +
  plot_layout(guides = "collect") +
  plot_annotation(
    tag_levels = "a",
    caption = paste(
      "Five predeclared DEM trajectories are deterministic controlled cases, not independent population replicates.",
      "Static accessibility is shown once per size; within-size lines connect fixed loading points only.",
      equal_count_caption
    ),
    theme = theme(
      plot.caption = element_text(family = "Helvetica", size = 5.7,
                                  colour = palette[["muted"]], hjust = 0)
    )
  ) & theme(legend.position = "bottom")

base <- file.path(out_dir, "geometry_transport_interplay")
width_in <- 183 / 25.4
height_in <- 150 / 25.4
svglite::svglite(paste0(base, ".svg"), width = width_in, height = height_in)
print(figure)
dev.off()
grDevices::cairo_pdf(paste0(base, ".pdf"), width = width_in, height = height_in,
                     family = "Helvetica", onefile = TRUE)
print(figure)
dev.off()
grDevices::cairo_ps(paste0(base, ".eps"), width = width_in, height = height_in,
                    family = "Helvetica", onefile = FALSE,
                    fallback_resolution = 600)
print(figure)
dev.off()
ragg::agg_tiff(paste0(base, ".tiff"), width = width_in, height = height_in,
               units = "in", res = 600, background = "white", compression = "lzw")
print(figure)
dev.off()
ragg::agg_png(paste0(base, ".png"), width = width_in, height = height_in,
              units = "in", res = 300, background = "white")
print(figure)
dev.off()

write.csv(df, paste0(base, "_figure_source_data.csv"), row.names = FALSE, quote = TRUE)
validation <- list(
  schema_version = 1L,
  status = if (mode == "terminal" && r_loading_shape_passed) {
    "complete_terminal_k5_r_validation"
  } else {
    "preterminal_k5_r_validation"
  },
  backend = "R_only",
  terminal_mode = identical(mode, "terminal"),
  case_count = nrow(raw),
  expected_design_passed = identical(observed, expected),
  near_matched_pair_passed = near_match_ok,
  equal_count_direction_passed = equal_count_direction_ok,
  equal_count_direction = list(
    classification = equal_classification,
    static_direction = static_direction,
    realized_direction = realized_direction,
    absolute_realized_to_static_change_ratio = expected_ratio
  ),
  intended_relative_loading_difference = intended_near_match_difference,
  achieved_relative_loading_difference = achieved_near_match_difference,
  loading_shape_check_count = length(loading_shape_checks),
  loading_shape_checks = loading_shape_checks,
  all_loading_shape_checks_passed = r_loading_shape_passed,
  loading_response_by_size = loading_shape_r_results,
  scope = paste(
    "R independently recomputes the fixed-point loading response used by K5.",
    "These deterministic contrasts are descriptive and are not fitted loading laws."
  )
)
jsonlite::write_json(
  validation,
  paste0(base, "_r_validation.json"),
  auto_unbox = TRUE,
  pretty = TRUE,
  digits = 16
)
qa <- c(
  paste0("status=", ifelse(mode == "terminal",
                           "complete_terminal_k5_figure", "preterminal_k5_figure")),
  paste0("manuscript_claims_allowed=", ifelse(mode == "terminal", "true", "false")),
  "backend=R_only",
  "core_conclusion=static_path_existence_is_insufficient_to_predict_finite_time_penetration_or_resolved_structural_response",
  "archetype=quantitative_grid",
  "final_size_mm=183x150",
  paste0("case_count=", nrow(df)),
  paste0("r_equal_count_direction_passed=",
         ifelse(equal_count_direction_ok, "true", "false")),
  paste0("equal_count_direction_classification=", equal_classification),
  paste0("static_size_level_count=", nrow(static)),
  paste0("r_loading_shape_validation_passed=",
         ifelse(r_loading_shape_passed, "true", "false")),
  paste0("r_loading_shape_check_count=", length(loading_shape_checks)),
  "n_definition=five_predeclared_deterministic_DEM_trajectories",
  "independent_population_replicates=none",
  "center=not_applicable",
  "spread=not_applicable",
  "inferential_test=none",
  "multiple_comparison_correction=not_applicable",
  "loading_lines=descriptive_connections_between_fixed_points_not_fitted_laws",
  paste0("near_matched_pair_intended_relative_loading_mismatch=",
         format(intended_near_match_difference, digits = 16)),
  paste0("near_matched_pair_achieved_relative_loading_mismatch=",
         format(achieved_near_match_difference, digits = 16)),
  paste0(
    "near_matched_pair_insertion_completion_fraction=",
    if (nrow(near_matched) == 2L) {
      paste(format(near_matched$insertion_completion_fraction, trim = TRUE),
            collapse = ",")
    } else {
      "unavailable"
    }
  ),
  "static_accessibility_rows=two_size_levels_not_five_replicates",
  "raster_image_adjustments=none_pure_quantitative_plot",
  "exports=svg_pdf_eps_tiff600_png300",
  paste0("source_csv=", input_csv),
  paste0("summary_json=", summary_json)
)
writeLines(qa, paste0(base, "_qa.txt"))
cat(sprintf("K5_R_FIGURE_COMPLETE mode=%s cases=%d output=%s\n",
            mode, nrow(df), normalizePath(out_dir, winslash = "/", mustWork = TRUE)))
