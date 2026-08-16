#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(2L, 3L)) {
  stop(paste(
    "Usage: analyze_high_loading_postfeed_rearrangement.R",
    "INPUT_CSV OUT_DIR [preterminal|terminal]"
  ))
}
input_csv <- args[[1]]
out_dir <- args[[2]]
mode <- if (length(args) == 3L) args[[3]] else "preterminal"
if (!mode %in% c("preterminal", "terminal")) {
  stop("mode must be preterminal or terminal")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

d <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
required <- c(
  "case_id", "source_timestep", "physical_time_s",
  "source_frame_fine_particle_count", "void_fraction_loss_phase_median",
  "void_fraction_loss_phase_min", "void_fraction_loss_phase_max",
  "void_fraction_loss_phase_span"
)
missing <- setdiff(required, names(d))
if (length(missing) > 0L) {
  stop("Missing columns: ", paste(missing, collapse = ", "))
}
minimum_full_counts <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 66L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 79L
)
expected_full_spacing <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 250000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 125000L
)
expected_terminal_steps <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 25125000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 12562500L
)
if (!setequal(unique(d$case_id), names(minimum_full_counts))) {
  stop("Expected the two-case high-loading scan")
}
if (!all(table(d$case_id)[names(minimum_full_counts)] >= minimum_full_counts)) {
  stop("Incomplete per-case frame counts")
}
for (case_id in names(minimum_full_counts)) {
  steps <- sort(as.integer(d$source_timestep[d$case_id == case_id]))
  differences <- diff(steps)
  exact_terminal_tail <-
    steps[[length(steps)]] == expected_terminal_steps[[case_id]] &&
      all(differences[-length(differences)] == expected_full_spacing[[case_id]]) &&
      differences[[length(differences)]] > 0L &&
      differences[[length(differences)]] < expected_full_spacing[[case_id]]
  spacing_ok <- if (mode == "terminal") {
    length(steps) == 102L && exact_terminal_tail
  } else {
    all(differences == expected_full_spacing[[case_id]]) || exact_terminal_tail
  }
  if (steps[[1]] != 0L || anyDuplicated(steps) || !spacing_ok) {
    stop("Incomplete, duplicated or nonuniform full sequence for ", case_id)
  }
}

d$time_ms <- d$physical_time_s * 1e3
d <- d[order(d$case_id, d$source_timestep), , drop = FALSE]

case_labels <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = "df/dp = 0.10",
  "paper1_clogging_df0p2_ug0p5_n30000" = "df/dp = 0.20"
)
expected_postfeed <- list(
  "paper1_clogging_df0p1_ug0p5_n30000" = c(min_frames = 6L, start_ms = 60),
  "paper1_clogging_df0p2_ug0p5_n30000" = c(min_frames = 19L, start_ms = 30)
)

rows <- list()
interval_rows <- list()
postfeed_series <- list()
for (case_id in names(minimum_full_counts)) {
  x <- d[
    d$case_id == case_id & d$source_frame_fine_particle_count == 30000,
    , drop = FALSE
  ]
  x <- x[order(x$source_timestep), , drop = FALSE]
  spec <- expected_postfeed[[case_id]]
  if (nrow(x) < spec[["min_frames"]] ||
      abs(x$time_ms[[1]] - spec[["start_ms"]]) > 1e-9 ||
      any(diff(x$source_frame_fine_particle_count) != 0)) {
    stop("Unexpected post-feed sequence for ", case_id)
  }
  dt <- diff(x$time_ms)
  dy <- diff(x$void_fraction_loss_phase_median)
  if (any(dt <= 0)) stop("Non-increasing saved times for ", case_id)
  fit <- lm(void_fraction_loss_phase_median ~ time_ms, data = x)
  start_value <- x$void_fraction_loss_phase_median[[1]]
  end_value <- x$void_fraction_loss_phase_median[[nrow(x)]]
  net_change <- end_value - start_value
  max_envelope_span <- max(x$void_fraction_loss_phase_span)
  slopes <- dy / dt
  rows[[case_id]] <- data.frame(
    case_id = case_id,
    case_label = unname(case_labels[[case_id]]),
    postfeed_frame_count = nrow(x),
    postfeed_interval_count = length(dt),
    postfeed_start_time_ms = x$time_ms[[1]],
    postfeed_end_time_ms = x$time_ms[[nrow(x)]],
    postfeed_duration_ms = x$time_ms[[nrow(x)]] - x$time_ms[[1]],
    median_loss_start = start_value,
    median_loss_end = end_value,
    median_loss_net_change = net_change,
    median_loss_relative_change_percent = 100 * (end_value / start_value - 1),
    all_saved_intervals_nondecreasing = all(dy >= -1e-15),
    linear_slope_loss_per_ms = unname(coef(fit)[["time_ms"]]),
    linear_fit_r_squared = summary(fit)$r.squared,
    median_interval_slope_loss_per_ms = median(slopes),
    minimum_interval_slope_loss_per_ms = min(slopes),
    maximum_interval_slope_loss_per_ms = max(slopes),
    maximum_grid_origin_envelope_span = max_envelope_span,
    net_change_to_maximum_envelope_span_ratio = net_change / max_envelope_span,
    final_grid_origin_relative_span_percent =
      100 * x$void_fraction_loss_phase_span[[nrow(x)]] / end_value,
    stringsAsFactors = FALSE
  )
  interval_rows[[case_id]] <- data.frame(
    case_id = case_id,
    case_label = unname(case_labels[[case_id]]),
    interval_start_time_ms = head(x$time_ms, -1),
    interval_end_time_ms = tail(x$time_ms, -1),
    interval_duration_ms = dt,
    median_loss_increment = dy,
    median_loss_slope_per_ms = slopes,
    stringsAsFactors = FALSE
  )
  postfeed_series[[case_id]] <- x
}

metrics <- do.call(rbind, rows)
rownames(metrics) <- NULL
intervals <- do.call(rbind, interval_rows)
rownames(intervals) <- NULL

p1 <- postfeed_series[["paper1_clogging_df0p1_ug0p5_n30000"]]
p2 <- postfeed_series[["paper1_clogging_df0p2_ug0p5_n30000"]]
start_ratio <- p2$void_fraction_loss_phase_median[[1]] /
  p1$void_fraction_loss_phase_median[[1]]
end_ratio <- p2$void_fraction_loss_phase_median[[nrow(p2)]] /
  p1$void_fraction_loss_phase_median[[nrow(p1)]]
rate_ratio <- metrics$linear_slope_loss_per_ms[
  metrics$case_id == names(minimum_full_counts)[[2]]
] / metrics$linear_slope_loss_per_ms[
  metrics$case_id == names(minimum_full_counts)[[1]]
]

summary_data <- list(
  schema_version = 1,
  status = if (mode == "terminal") {
    "complete_terminal_postfeed_domain_occupation_evolution"
  } else {
    "complete_preterminal_postfeed_domain_occupation_evolution"
  },
  manuscript_claims_allowed = mode == "terminal",
  analysis_mode = mode,
  scope = paste(
    "Deterministic fixed-domain void-fraction evolution after the inserted-fine count first reaches 30,000;",
    "the paired particle-ID analysis is required to distinguish continued domain admission from internal rearrangement,",
    "and the slopes are neither terminal P4 results nor material compaction rates."
  ),
  source_frame_count = nrow(d),
  case_count = length(minimum_full_counts),
  all_cases_nondecreasing = all(metrics$all_saved_intervals_nondecreasing),
  start_median_ratio_df0p2_over_df0p1 = start_ratio,
  latest_median_ratio_df0p2_over_df0p1 = end_ratio,
  saved_frame_ordering_reversed = start_ratio < 1 && end_ratio > 1,
  linear_postfeed_slope_ratio_df0p2_over_df0p1 = unname(rate_ratio),
  cases = split(metrics, seq_len(nrow(metrics))),
  source_csv = normalizePath(input_csv, winslash = "/", mustWork = TRUE)
)

write.csv(metrics, file.path(out_dir, "postfeed_rearrangement_metrics.csv"),
          row.names = FALSE, quote = TRUE)
write.csv(intervals, file.path(out_dir, "postfeed_rearrangement_intervals.csv"),
          row.names = FALSE, quote = TRUE)
write_json(
  summary_data,
  file.path(out_dir, "postfeed_rearrangement_summary.json"),
  pretty = TRUE, auto_unbox = TRUE, digits = 16, na = "null"
)

cat(sprintf(
  paste0(
    "POSTFEED_COMPLETE mode=%s cases=%d frames=%d ordering_reversed=%s ",
    "slope_ratio=%.6f output=%s\n"
  ),
  mode, nrow(metrics), sum(metrics$postfeed_frame_count),
  ifelse(summary_data$saved_frame_ordering_reversed, "true", "false"),
  rate_ratio, normalizePath(out_dir, winslash = "/", mustWork = TRUE)
))
