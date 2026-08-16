#!/usr/bin/env Rscript

# Independently validate and render the completed 25-cell baseline BTC matrix.

suppressPackageStartupMessages({
  required <- c("ggplot2", "scales", "svglite", "jsonlite", "patchwork")
  missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0L) stop("Missing R package(s): ", paste(missing, collapse = ", "))
  library(ggplot2)
  library(patchwork)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "paper1_figure_style.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: render_btc_matrix.R INPUT_BASELINE_MATRIX_CSV AUDITED_CLAIMS_JSON OUTPUT_DIRECTORY")
}
input_csv <- normalizePath(args[[1]], mustWork = TRUE)
claims_json <- normalizePath(args[[2]], mustWork = TRUE)
output_dir <- args[[3]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(input_csv, check.names = FALSE, stringsAsFactors = FALSE)
required_columns <- c("groups", "df_over_dp", "gas_velocity_m_s", "btc_at_0p04")
if (!all(required_columns %in% names(data))) {
  stop("Input table lacks required columns: ", paste(setdiff(required_columns, names(data)), collapse = ", "))
}
validation_columns <- c(
  "run_id", "status", "groups", "df_over_dp", "gas_velocity_m_s",
  "sample_time_s", "sample_lag_before_s", "sample_lag_after_s",
  "sample_bracket_width_s", "btc_at_0p04", "btc_upper",
  "outlet_count_at_0p04", "inserted_count_final",
  "open_collector_particle_accounting_passed"
)
if (!all(validation_columns %in% names(data))) {
  stop("Input table lacks R validation columns: ", paste(setdiff(validation_columns, names(data)), collapse = ", "))
}
data <- data[grepl("baseline_matrix", data$groups, fixed = TRUE), validation_columns]
sizes <- c(0.0175, 0.0200, 0.0225, 0.0250, 0.0300)
velocities <- c(1.0, 1.5, 2.0, 2.5, 3.0)
if (nrow(data) != 25L || !setequal(data$df_over_dp, sizes) ||
    !setequal(data$gas_velocity_m_s, velocities)) {
  stop("BTC matrix must contain the declared 5 x 5 baseline design")
}
keys <- paste(data$df_over_dp, data$gas_velocity_m_s, sep = "|")
expected_keys <- as.vector(outer(sizes, velocities, function(x, y) paste(x, y, sep = "|")))
if (anyDuplicated(keys) || !setequal(keys, expected_keys)) {
  stop("BTC matrix has duplicate or missing size--velocity cells")
}
if (any(!is.finite(data$btc_at_0p04)) || any(data$btc_at_0p04 < 0) ||
    any(data$btc_at_0p04 > 0.01)) {
  stop("BTC values fall outside the declared 0--0.01 display range")
}

claims <- jsonlite::read_json(claims_json, simplifyVector = TRUE)
tol <- 1e-12
nearly_equal <- function(x, y) isTRUE(abs(as.numeric(x) - as.numeric(y)) <= tol)
velocity_monotonic <- vapply(
  sizes,
  function(size) {
    values <- data$btc_at_0p04[data$df_over_dp == size][order(data$gas_velocity_m_s[data$df_over_dp == size])]
    length(values) == length(velocities) && all(diff(values) >= -tol)
  },
  logical(1)
)
size_monotonic <- vapply(
  velocities,
  function(velocity) {
    values <- data$btc_at_0p04[data$gas_velocity_m_s == velocity][order(data$df_over_dp[data$gas_velocity_m_s == velocity])]
    length(values) == length(sizes) && all(diff(values) <= tol)
  },
  logical(1)
)
observed <- list(
  btc_min = min(data$btc_at_0p04),
  btc_max = max(data$btc_at_0p04),
  cases_with_nonzero_btc = sum(data$btc_at_0p04 > tol),
  outlet_count_max = max(data$outlet_count_at_0p04),
  maximum_lag_before_s = max(data$sample_lag_before_s),
  maximum_lag_after_s = max(data$sample_lag_after_s),
  maximum_bracket_width_s = max(data$sample_bracket_width_s),
  maximum_btc_interval_width = max(data$btc_upper - data$btc_at_0p04),
  velocity_monotonic_sequences = sum(velocity_monotonic),
  size_monotonic_sequences = sum(size_monotonic),
  size_violation_velocities_m_s = velocities[!size_monotonic]
)
response_claim <- claims$baseline_response_range
sampling_claim <- claims$observation_window_sampling_audit
monotonicity_claim <- claims$monotonicity
r_checks <- list(
  exact_25_cell_design = nrow(data) == 25L && !anyDuplicated(keys) && setequal(keys, expected_keys),
  unique_run_ids = !anyDuplicated(data$run_id),
  terminal_case_status = all(data$status == "complete"),
  finite_scan_values = all(is.finite(unlist(data[c(
    "df_over_dp", "gas_velocity_m_s", "sample_time_s", "sample_lag_before_s",
    "sample_lag_after_s", "sample_bracket_width_s", "btc_at_0p04", "btc_upper",
    "outlet_count_at_0p04", "inserted_count_final"
  )]))),
  particle_accounting_complete = all(tolower(as.character(data$open_collector_particle_accounting_passed)) == "true"),
  common_inserted_count = length(unique(data$inserted_count_final)) == 1L && unique(data$inserted_count_final) == 3000L,
  requested_horizon_bracketed = all(data$sample_time_s <= 0.04 + tol) && all(data$sample_time_s + data$sample_lag_after_s >= 0.04 - tol),
  btc_min_matches_claim = nearly_equal(observed$btc_min, response_claim$btc_min),
  btc_max_matches_claim = nearly_equal(observed$btc_max, response_claim$btc_max),
  nonzero_case_count_matches_claim = observed$cases_with_nonzero_btc == response_claim$cases_with_nonzero_btc,
  maximum_outlet_count_matches_claim = observed$outlet_count_max == response_claim$outlet_count_max,
  sampling_lag_before_matches_claim = nearly_equal(observed$maximum_lag_before_s, sampling_claim$maximum_lag_before_s),
  sampling_lag_after_matches_claim = nearly_equal(observed$maximum_lag_after_s, sampling_claim$maximum_lag_after_s),
  sampling_bracket_matches_claim = nearly_equal(observed$maximum_bracket_width_s, sampling_claim$maximum_bracket_width_s),
  btc_interval_width_matches_claim = nearly_equal(observed$maximum_btc_interval_width, sampling_claim$maximum_btc_interval_width),
  velocity_monotonicity_matches_claim = observed$velocity_monotonic_sequences == monotonicity_claim$velocity_monotonic_sequences,
  size_monotonicity_matches_claim = observed$size_monotonic_sequences == monotonicity_claim$size_monotonic_sequences,
  single_size_exception_at_2p5_m_s = length(observed$size_violation_velocities_m_s) == 1L && nearly_equal(observed$size_violation_velocities_m_s[[1]], 2.5)
)
r_all_checks_passed <- all(unlist(r_checks, use.names = FALSE))
if (!r_all_checks_passed) {
  failed <- names(r_checks)[!unlist(r_checks, use.names = FALSE)]
  stop("baseline parameter-scan R validation failed: ", paste(failed, collapse = ", "))
}

size_labels <- c("0.0175", "0.02", "0.0225", "0.025", "0.03")
velocity_labels <- c("1", "1.5", "2", "2.5", "3")
data$size_factor <- factor(
  data$df_over_dp, levels = sizes, labels = size_labels, ordered = TRUE
)
data$velocity_factor <- factor(
  data$gas_velocity_m_s, levels = velocities, labels = velocity_labels, ordered = TRUE
)
# Four decimals keep the smallest non-zero finite-count response (1/3000)
# visually distinct from an exact zero. Three decimals would render 0.000333
# as 0.000 and contradict the finite-window zero interpretation in the caption.
data$passage_state <- factor(ifelse(data$btc_at_0p04 > 0, "Observed passage", "Finite-window zero"),
                             levels = c("Finite-window zero", "Observed passage"))
matrix_plot <- ggplot(data, aes(x = velocity_factor, y = size_factor, group = size_factor)) +
  geom_line(colour = "#C8C8C8", linewidth = 0.55) +
  geom_point(aes(size = btc_at_0p04, colour = passage_state, fill = passage_state),
             shape = 21, stroke = 0.85) +
  geom_point(data = data[data$btc_at_0p04 == max(data$btc_at_0p04), ],
             aes(size = btc_at_0p04), shape = 21, fill = "#1479FF",
             colour = "#E54747", stroke = 1.5, show.legend = FALSE) +
  scale_colour_manual(values = c("Finite-window zero" = "#111111",
                                 "Observed passage" = "#1479FF"), name = NULL) +
  scale_fill_manual(values = c("Finite-window zero" = "white",
                               "Observed passage" = "#BFDFFF"), name = NULL) +
  scale_size_continuous(range = c(1.2, 10.5), trans = "sqrt",
                        breaks = c(0.001, 0.004, 0.008),
                        labels = c("0.001", "0.004", "0.008"),
                        name = expression(italic(BTC))) +
  labs(
    x = expression("Gas velocity, " * italic(u)[g] * " (m/s)"),
    y = expression("Size ratio, " * italic(d)[f] / italic(d)[p])
  ) +
  guides(colour = guide_legend(order = 1), fill = "none",
         size = guide_legend(order = 2, nrow = 1)) +
  paper1_theme(base_size = 7.4) +
  theme(
    legend.position = "top", legend.box = "vertical",
    plot.margin = margin(3, 4, 3, 3, unit = "mm")
  )

velocity_summary <- aggregate(btc_at_0p04 ~ velocity_factor, data,
                              function(x) c(total = sum(x), positive = sum(x > 0)))
velocity_summary <- data.frame(
  velocity_factor = velocity_summary$velocity_factor,
  total = velocity_summary$btc_at_0p04[, "total"],
  positive = velocity_summary$btc_at_0p04[, "positive"]
)
size_summary <- aggregate(btc_at_0p04 ~ size_factor, data,
                          function(x) c(total = sum(x), positive = sum(x > 0)))
size_summary <- data.frame(
  size_factor = size_summary$size_factor,
  total = size_summary$btc_at_0p04[, "total"],
  positive = size_summary$btc_at_0p04[, "positive"]
)
bottom_plot <- ggplot(velocity_summary, aes(velocity_factor, total)) +
  geom_segment(aes(xend = velocity_factor, y = 0, yend = total), colour = "#1479FF", linewidth = 1.0) +
  geom_point(shape = 21, size = 2.4, fill = "white", colour = "#1479FF", stroke = 0.9) +
  geom_text(aes(label = paste0("n+ = ", positive)), vjust = -0.25, size = 2.25,
            colour = "#111111", fontface = "bold") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.24))) +
  labs(x = expression("Gas velocity, " * italic(u)[g] * " (m/s)"),
       y = expression(Sigma*italic(BTC))) +
  paper1_theme(base_size = 7.0) + theme(legend.position = "none")
right_plot <- ggplot(size_summary, aes(size_factor, total)) +
  geom_segment(aes(xend = size_factor, y = 0, yend = total), colour = "#E54747", linewidth = 1.0) +
  geom_point(shape = 21, size = 2.4, fill = "white", colour = "#E54747", stroke = 0.9) +
  geom_text(aes(label = paste0("n+ = ", positive)), hjust = -0.10, size = 2.25,
            colour = "#111111", fontface = "bold") +
  scale_y_continuous(expand = expansion(mult = c(0.08, 0.36))) +
  coord_flip() +
  labs(x = NULL, y = expression(Sigma*italic(BTC))) +
  paper1_theme(base_size = 7.0) +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), legend.position = "none")
plot <- (matrix_plot + right_plot + plot_layout(widths = c(1, 0.34))) /
  (bottom_plot + plot_spacer() + plot_layout(widths = c(1, 0.34))) +
  plot_layout(heights = c(1, 0.34))

stem <- file.path(output_dir, "open_outlet_btc_matrix")
width_mm <- 183
height_mm <- 118
paper1_export(plot, stem, width_mm, height_mm)

sha256 <- function(path) {
  output <- system2("shasum", c("-a", "256", shQuote(path)), stdout = TRUE)
  strsplit(output[[1]], "[[:space:]]+")[[1]][[1]]
}
validation_path <- file.path(output_dir, "open_outlet_btc_matrix_r_validation.json")
validation <- list(
  schema_version = 1L,
  status = "complete_baseline_parameter_scan_r_validation",
  backend = "R_only",
  terminal_mode = TRUE,
  case_count = nrow(data),
  check_count = length(r_checks),
  checks = r_checks,
  all_checks_passed = r_all_checks_passed,
  recomputed = observed,
  scope = paste(
    "R independently checks the complete 5 x 5 size--velocity scan, finite-window",
    "sampling bracket, BTC response range and the single size-monotonicity exception."
  )
)
jsonlite::write_json(validation, validation_path, pretty = TRUE, auto_unbox = TRUE, digits = 16)
outputs <- paste0(stem, c(".pdf", ".svg", ".eps", ".tiff", ".png"))
metadata <- list(
  schema_version = 1,
  backend = "R_only",
  input = list(path = input_csv, sha256 = sha256(input_csv), rows = nrow(data)),
  audited_claims = list(path = claims_json, sha256 = sha256(claims_json)),
  r_validation = list(
    path = validation_path,
    sha256 = sha256(validation_path),
    status = validation$status,
    check_count = validation$check_count
  ),
  declared_design = list(df_over_dp = sizes, gas_velocity_m_s = velocities),
  display = list(
    fill_limits = c(0, 0.01), palette = "cividis",
    adaptive_label_contrast = TRUE, cell_label_digits = 4L,
    exact_zero_visually_distinct = TRUE
  ),
  outputs = setNames(lapply(outputs, function(path) list(path = path, sha256 = sha256(path))), basename(outputs))
)
jsonlite::write_json(metadata, paste0(stem, "_r_figure.json"), pretty = TRUE, auto_unbox = TRUE)
message(paste0(stem, ".png"))
