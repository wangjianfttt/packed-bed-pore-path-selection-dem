#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(jsonlite)
  library(svglite)
  library(ragg)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: analyze_high_loading_prefix_stability.R INPUT_ROOT OUT_DIR")
}
input_root <- normalizePath(args[[1]], mustWork = TRUE)
out_dir <- args[[2]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

particle_dirs <- list.dirs(input_root, recursive = FALSE, full.names = TRUE)
particle_dirs <- particle_dirs[grepl("^postfeed_particle_kinematics_[0-9]+frame_snapshot$",
                                     basename(particle_dirs))]
if (length(particle_dirs) < 3L) {
  stop("At least three saved-prefix particle analyses are required")
}

extract_frame_count <- function(path) {
  as.integer(sub(".*_([0-9]+)frame_snapshot$", "\\1", basename(path)))
}

rows <- list()
sources <- list()
row_index <- 0L
for (particle_dir in particle_dirs[order(vapply(particle_dirs, extract_frame_count, integer(1)))]) {
  frame_count <- extract_frame_count(particle_dir)
  domain_dir <- file.path(input_root,
                          sprintf("postfeed_domain_occupation_%dframe_snapshot", frame_count))
  particle_path <- file.path(particle_dir, "postfeed_particle_kinematics_summary.json")
  domain_path <- file.path(domain_dir, "postfeed_rearrangement_summary.json")
  if (!file.exists(particle_path) || !file.exists(domain_path)) {
    stop(sprintf("Missing paired prefix evidence for %d frames", frame_count))
  }
  particle <- fromJSON(particle_path, simplifyVector = FALSE)
  domain <- fromJSON(domain_path, simplifyVector = FALSE)
  if (!identical(particle$manuscript_claims_allowed, FALSE) ||
      !identical(domain$manuscript_claims_allowed, FALSE)) {
    stop("Prefix stability accepts preterminal evidence only")
  }
  if (!isTRUE(particle$all_frames_have_30000_unique_particles) ||
      !isTRUE(domain$all_cases_nondecreasing) ||
      as.integer(domain$source_frame_count) != frame_count) {
    stop(sprintf("Prefix integrity failed for %d frames", frame_count))
  }
  sources[[length(sources) + 1L]] <- list(
    frame_count = frame_count,
    particle_summary = normalizePath(particle_path),
    domain_summary = normalizePath(domain_path)
  )
  case_keys <- intersect(names(particle$case_metrics), names(domain$cases))
  if (length(case_keys) != 2L) stop("Every prefix must contain both P4 cases")
  for (case_key in case_keys) {
    p <- particle$case_metrics[[case_key]][[1]]
    d <- domain$cases[[case_key]][[1]]
    if (!identical(p$case_id, d$case_id)) stop("Particle and CT case IDs differ")
    row_index <- row_index + 1L
    rows[[row_index]] <- data.frame(
      combined_frame_count = frame_count,
      particle_source_frame_count = as.integer(particle$source_frame_count),
      case_id = p$case_id,
      case_label = p$case_label,
      duration_ms = as.numeric(p$duration_ms),
      net_packed_count_change = as.integer(p$net_packed_count_change),
      net_admitted_solid_volume_m3 = as.numeric(p$net_admitted_solid_volume_m3),
      exact_slab_solid_volume_change_m3 =
        as.numeric(p$exact_fine_solid_volume_in_ct_slab_change_m3),
      void_loss_from_exact_volume =
        as.numeric(p$expected_void_loss_from_exact_slab_volume_change),
      median_fixed_domain_void_loss_change = as.numeric(d$median_loss_net_change),
      observed_to_exact_volume_ratio = as.numeric(p$observed_to_exact_slab_volume_ratio),
      linear_void_loss_slope_per_ms = as.numeric(d$linear_slope_loss_per_ms),
      linear_fit_r_squared = as.numeric(d$linear_fit_r_squared),
      grid_origin_envelope_span = as.numeric(d$maximum_grid_origin_envelope_span),
      signal_to_grid_envelope_ratio =
        as.numeric(d$net_change_to_maximum_envelope_span_ratio),
      all_saved_intervals_nondecreasing = isTRUE(d$all_saved_intervals_nondecreasing),
      stringsAsFactors = FALSE
    )
  }
}

table <- do.call(rbind, rows)
table <- table[order(table$case_id, table$duration_ms, table$combined_frame_count), ]
if (any(!is.finite(unlist(table[vapply(table, is.numeric, logical(1))])))) {
  stop("Prefix table contains a non-finite numeric value")
}

case_summaries <- lapply(split(table, table$case_id), function(group) {
  unique_group <- group[!duplicated(round(group$duration_ms, 9)), ]
  unique_group <- unique_group[order(unique_group$duration_ms), ]
  closure_error <- abs(unique_group$observed_to_exact_volume_ratio - 1)
  slope_mean <- mean(unique_group$linear_void_loss_slope_per_ms)
  slope_cv <- stats::sd(unique_group$linear_void_loss_slope_per_ms) / slope_mean
  list(
    case_id = unique_group$case_id[[1]],
    case_label = unique_group$case_label[[1]],
    prefix_count = nrow(group),
    unique_duration_count = nrow(unique_group),
    duration_range_ms = c(min(unique_group$duration_ms), max(unique_group$duration_ms)),
    maximum_absolute_closure_error = max(closure_error),
    closure_within_one_percent = max(closure_error) <= 0.01,
    net_admitted_volume_nondecreasing =
      all(diff(unique_group$net_admitted_solid_volume_m3) >= -1e-18),
    fixed_domain_void_loss_nondecreasing =
      all(diff(unique_group$median_fixed_domain_void_loss_change) >= -1e-12),
    minimum_linear_fit_r_squared = min(unique_group$linear_fit_r_squared),
    linear_slope_coefficient_of_variation = slope_cv,
    minimum_signal_to_grid_envelope_ratio =
      min(unique_group$signal_to_grid_envelope_ratio)
  )
})

all_pass <- all(vapply(case_summaries, function(item) {
  isTRUE(item$closure_within_one_percent) &&
    isTRUE(item$net_admitted_volume_nondecreasing) &&
    isTRUE(item$fixed_domain_void_loss_nondecreasing) &&
    item$minimum_linear_fit_r_squared >= 0.95 &&
    item$minimum_signal_to_grid_envelope_ratio >= 3
}, logical(1)))
if (!all_pass) stop("One or more prefix-stability conditions failed")

csv_path <- file.path(out_dir, "high_loading_postfeed_prefix_stability.csv")
json_path <- file.path(out_dir, "high_loading_postfeed_prefix_stability.json")
write.csv(table, csv_path, row.names = FALSE, quote = TRUE)
record <- list(
  schema_version = 1,
  status = "complete_preterminal_prefix_stability",
  analysis_mode = "preterminal",
  manuscript_claims_allowed = FALSE,
  scope = paste(
    "Saved-prefix consistency of particle-ID volume balance and fixed-domain",
    "numerical-CT evolution; this does not replace either terminal P4 endpoint."
  ),
  prefix_count = length(particle_dirs),
  case_count = length(case_summaries),
  all_prefix_stability_conditions_passed = all_pass,
  conditions = list(
    maximum_absolute_closure_error = 0.01,
    minimum_linear_fit_r_squared = 0.95,
    minimum_signal_to_grid_envelope_ratio = 3
  ),
  case_summaries = unname(case_summaries),
  sources = sources
)
write_json(record, json_path, pretty = TRUE, auto_unbox = TRUE, digits = 16)

navy <- "#2F5597"
vermilion <- "#D55E00"
green <- "#009E73"
draw_figure <- function() {
  par(mfrow = c(1, 3), mar = c(4.2, 4.6, 2.1, 0.8),
      oma = c(0, 0, 0.6, 0), family = "sans", las = 1)
  colours <- setNames(c(navy, vermilion), sort(unique(table$case_id)))
  pchs <- setNames(c(16, 17), sort(unique(table$case_id)))
  for (panel in seq_len(3)) {
    if (panel == 1L) {
      y <- table$observed_to_exact_volume_ratio
      ylim <- range(c(0.985, 1.015, y))
      ylabel <- "CT loss / exact-volume loss"
    } else if (panel == 2L) {
      y <- table$linear_void_loss_slope_per_ms * 1e5
      ylim <- range(y) * c(0.93, 1.07)
      ylabel <- expression("Linear slope"~(10^{-5}~ms^{-1}))
    } else {
      y <- table$signal_to_grid_envelope_ratio
      ylim <- c(0, max(y) * 1.12)
      ylabel <- "Signal / grid-origin envelope"
    }
    plot(NA, xlim = range(table$duration_ms), ylim = ylim,
         xlab = "Post-feed duration (ms)", ylab = ylabel,
         bty = "l", xaxs = "i", yaxs = "i")
    if (panel == 1L) {
      abline(h = 1, col = "#666666", lty = 2)
      abline(h = c(0.99, 1.01), col = "#AAAAAA", lty = 3)
    }
    if (panel == 3L) abline(h = 3, col = "#666666", lty = 2)
    for (case_id in sort(unique(table$case_id))) {
      g <- table[table$case_id == case_id, ]
      g <- g[order(g$duration_ms, g$combined_frame_count), ]
      yy <- if (panel == 1L) g$observed_to_exact_volume_ratio else if (panel == 2L) {
        g$linear_void_loss_slope_per_ms * 1e5
      } else g$signal_to_grid_envelope_ratio
      lines(g$duration_ms, yy, col = colours[[case_id]], lwd = 1.3)
      points(g$duration_ms, yy, col = colours[[case_id]], pch = pchs[[case_id]], cex = 0.9)
    }
    mtext(sprintf("(%s)", letters[[panel]]), side = 3, adj = 0, line = 0.3,
          font = 2, cex = 0.9)
    if (panel == 1L) {
      legend("bottomright", legend = c("df/dp = 0.10", "df/dp = 0.20"),
             col = c(navy, vermilion), pch = c(16, 17), lty = 1,
             bty = "n", cex = 0.78)
    }
  }
}

base <- file.path(out_dir, "high_loading_postfeed_prefix_stability")
svglite(paste0(base, ".svg"), width = 9, height = 3.4, bg = "white")
draw_figure(); dev.off()
cairo_pdf(paste0(base, ".pdf"), width = 9, height = 3.4, family = "sans", bg = "white")
draw_figure(); dev.off()
agg_tiff(paste0(base, ".tiff"), width = 4500, height = 1700, units = "px",
         res = 500, compression = "lzw", background = "white")
draw_figure(); dev.off()
agg_png(paste0(base, ".png"), width = 2700, height = 1020, units = "px",
        res = 300, background = "white")
draw_figure(); dev.off()

cat(sprintf("P4_PREFIX_STABILITY_COMPLETE prefixes=%d cases=%d output=%s\n",
            length(particle_dirs), length(case_summaries), out_dir))
