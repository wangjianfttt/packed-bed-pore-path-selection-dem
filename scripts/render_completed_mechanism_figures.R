#!/usr/bin/env Rscript

# Render completed Paper 1 mechanism figures from frozen tabular evidence.
# This script is presentation-only and never reads raw DEM dumps.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
  library(jsonlite)
  library(svglite)
  library(ragg)
  library(scales)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "paper1_figure_style.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: render_completed_mechanism_figures.R PROJECT_ROOT")
root <- normalizePath(args[[1]], mustWork = TRUE)
production <- file.path(root, "results", "production")

read_required <- function(path, required, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  value <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(required, names(value))
  if (length(missing) > 0L) stop(label, " lacks columns: ", paste(missing, collapse = ", "))
  value
}

read_json_required <- function(path, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  jsonlite::fromJSON(path, simplifyVector = TRUE)
}

nearly_equal <- function(x, y, tolerance = 1e-12) {
  isTRUE(abs(as.numeric(x) - as.numeric(y)) <= tolerance)
}

sha256_file <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  sha256sum <- Sys.which("sha256sum")
  if (nzchar(sha256sum)) {
    output <- system2(sha256sum, shQuote(path), stdout = TRUE, stderr = TRUE)
  } else {
    shasum <- Sys.which("shasum")
    if (!nzchar(shasum)) stop("Neither sha256sum nor shasum is available")
    output <- system2(shasum, c("-a", "256", shQuote(path)), stdout = TRUE, stderr = TRUE)
  }
  digest <- strsplit(output[[1]], "[[:space:]]+")[[1]][[1]]
  if (!grepl("^[0-9a-f]{64}$", digest)) stop("Invalid SHA-256 output for ", path)
  digest
}

source_record <- function(path) {
  resolved <- normalizePath(path, mustWork = TRUE)
  relative <- substring(resolved, nchar(root) + 2L)
  list(path = relative, bytes = unname(file.info(resolved)$size), sha256 = sha256_file(resolved))
}

theme_paper <- paper1_theme()

tagged <- function(plot, tag) {
  plot + labs(tag = tag) +
    theme(plot.tag = element_text(face = "bold", size = 8),
          plot.tag.position = c(0.01, 0.99))
}

export_plot <- function(plot, base, width_mm, height_mm) {
  paper1_export(plot, base, width_mm, height_mm)
}

open_dir <- file.path(production, "open_outlet_evidence")
tables <- file.path(open_dir, "tables")
figures <- file.path(open_dir, "figures")

# Reporting sensitivity: repeated observation windows and interval-censored levels.
window <- read_required(file.path(tables, "open_outlet_observation_window_realizations.csv"),
                        c("release_seed", "window_s", "btc"), "observation-window table")
criteria <- read_required(file.path(tables, "open_outlet_criterion_sensitivity.csv"),
                          c("release_seed", "observation_time_s", "first_btc_0p005_s",
                            "first_btc_0p01_s", "first_btc_0p02_s",
                            "first_btc_0p005_interval_lower_s", "first_btc_0p005_interval_upper_s",
                            "first_btc_0p01_interval_lower_s", "first_btc_0p01_interval_upper_s",
                            "first_btc_0p02_interval_lower_s", "first_btc_0p02_interval_upper_s"),
                          "criterion table")
seed_levels <- sort(unique(criteria$release_seed))
seed_labels <- paste("Release seed", seed_levels)
seed_cols <- setNames(c("#1479FF", "#0057B8", "#E54747"), seed_labels)
window <- window |>
  mutate(seed = factor(paste("Release seed", release_seed), levels = seed_labels))
p5a <- ggplot(window, aes(window_s, btc, colour = seed, shape = seed, linetype = seed,
                          group = seed)) +
  geom_line(linewidth = 0.90) + geom_point(size = 1.9, fill = "white", stroke = 0.82) +
  scale_colour_manual(values = seed_cols) + scale_shape_manual(values = c(21, 22, 24)) +
  scale_linetype_manual(values = c("solid", "dashed", "dotted")) +
  scale_x_continuous(breaks = c(0.04, 0.08, 0.12)) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
  labs(x = "Observation time (s)", y = expression(paste("Cumulative ", italic(BTC)))) +
  theme_paper + theme(legend.position = c(0.28, 0.77))

criterion_specs <- data.frame(
  level = factor(c("0.5", "1", "2"), levels = c("0.5", "1", "2")),
  value = c("first_btc_0p005_s", "first_btc_0p01_s", "first_btc_0p02_s"),
  lower = c("first_btc_0p005_interval_lower_s", "first_btc_0p01_interval_lower_s",
            "first_btc_0p02_interval_lower_s"),
  upper = c("first_btc_0p005_interval_upper_s", "first_btc_0p01_interval_upper_s",
            "first_btc_0p02_interval_upper_s")
)
criterion_long <- bind_rows(lapply(seq_len(nrow(criterion_specs)), function(i) {
  data.frame(release_seed = criteria$release_seed, level = criterion_specs$level[[i]],
             attained = criteria[[criterion_specs$value[[i]]]],
             lower = criteria[[criterion_specs$lower[[i]]]],
             upper = criteria[[criterion_specs$upper[[i]]]],
             endpoint = criteria$observation_time_s)
})) |>
  mutate(level = factor(level, levels = c("0.5", "1", "2")),
         seed = factor(paste("Release seed", release_seed), levels = seed_labels),
         plotted = ifelse(is.na(attained), endpoint, attained),
         state = ifelse(is.na(attained), "Right-censored", "Attained"))
p5b <- ggplot(criterion_long, aes(level, plotted, colour = seed, shape = seed, group = seed)) +
  geom_errorbar(data = filter(criterion_long, state == "Attained"),
                aes(ymin = lower, ymax = upper), position = position_dodge(width = 0.55),
                width = 0.12, linewidth = 0.64) +
  geom_point(data = filter(criterion_long, state == "Attained"),
             position = position_dodge(width = 0.55), size = 1.9, fill = "white", stroke = 0.82) +
  geom_point(data = filter(criterion_long, state == "Right-censored"),
             position = position_dodge(width = 0.55), shape = 25, size = 2.1,
             fill = "white", stroke = 0.85, show.legend = FALSE) +
  scale_colour_manual(values = seed_cols) + scale_shape_manual(values = c(21, 22, 24)) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
  labs(x = expression(paste("Count-based ", italic(BTC), " level (%)")),
       y = "First-attainment interval or censoring time (s)") +
  theme_paper + theme(legend.position = c(0.27, 0.77))
reporting <- tagged(p5a, "(a)") + tagged(p5b, "(b)")
export_plot(reporting, file.path(figures, "open_outlet_reporting_sensitivity"), 183, 80)

# Mechanistic descriptor comparison.
baseline <- read_required(file.path(tables, "open_outlet_baseline_matrix.csv"),
                          c("btc_at_0p04"), "baseline matrix")
pairs <- read_required(file.path(tables, "open_outlet_near_equal_fdw_pairs.csv"),
                       c("left_drag_to_weight", "right_drag_to_weight",
                         "larger_minus_smaller_btc", "larger_minus_smaller_x99_over_dp"),
                       "near-equal force-ratio pairs")
models <- jsonlite::fromJSON(file.path(tables, "mechanistic_model_comparison.json"),
                            simplifyVector = FALSE)
model_names <- vapply(models, function(x) x$model, character(1))
display <- c(intercept_only = "Intercept only", size_only = "Size only",
             velocity_only = "Velocity only", force_ratio_only = "Fd/W",
             pore_transit_stokes_only = "Pore-transit St",
             force_plus_geometry = "Fd/W + size",
             size_velocity_interaction = "Size x velocity")
selected <- c("intercept_only", "force_ratio_only", "force_plus_geometry",
              "size_velocity_interaction")
pred_long <- bind_rows(lapply(models[model_names %in% selected], function(model) {
  data.frame(observed = baseline$btc_at_0p04,
             predicted = unlist(model$loocv_predicted_btc), model = model$model,
             rmse = model$rmse_loocv_btc)
})) |>
  mutate(label = factor(sprintf("%s\nRMSE %.1e", display[model], rmse),
                        levels = unique(sprintf("%s\nRMSE %.1e", display[model], rmse))),
         passage = factor(ifelse(observed > 0, "Observed passage", "Observed zero"),
                          levels = c("Observed zero", "Observed passage")))
limit <- 1.04 * max(c(pred_long$observed, pred_long$predicted, 0.01))
p6a <- ggplot(pred_long, aes(observed, predicted, colour = passage, shape = passage)) +
  geom_abline(slope = 1, intercept = 0, colour = "#111111", linetype = "dashed",
              linewidth = 0.55) +
  geom_point(fill = "white", size = 1.55, stroke = 0.85) +
  facet_wrap(~label, ncol = 2) +
  scale_colour_manual(values = c("Observed zero" = "#1479FF",
                                 "Observed passage" = "#E54747")) +
  scale_shape_manual(values = c("Observed zero" = 21, "Observed passage" = 24)) +
  scale_x_continuous(breaks = c(0, 0.005, 0.010), labels = c("0", ".005", ".010")) +
  scale_y_continuous(breaks = c(0, 0.005, 0.010), labels = c("0", ".005", ".010")) +
  coord_equal(xlim = c(0, limit), ylim = c(0, limit)) +
  labs(x = expression(paste("Observed ", italic(BTC))),
       y = expression(paste("Leave-one-out predicted ", italic(BTC)))) +
  theme_paper +
  theme(legend.position = "top", legend.justification = "left",
        legend.text = element_text(size = 6.5), strip.text = element_text(size = 6.8),
        panel.spacing = unit(3.0, "mm"))

error_long <- bind_rows(lapply(models, function(model) {
  data.frame(model = model$model,
             mode = c("Case LOOCV", "Held-out size", "Held-out velocity", "Independent bed"),
             rmse = c(model$rmse_loocv_btc, model$held_out_size_level_cv$rmse_btc,
                      model$held_out_velocity_level_cv$rmse_btc,
                      model$independent_packing_transfer$rmse_btc))
})) |>
  mutate(model = factor(model, levels = model_names, labels = unname(display[model_names])),
         mode = factor(mode, levels = c("Case LOOCV", "Held-out size", "Held-out velocity",
                                       "Independent bed"))) |>
  group_by(mode) |>
  mutate(mode_min = min(rmse), best = rmse == mode_min,
         value_label = scales::label_scientific(digits = 2)(rmse)) |>
  ungroup()
p6b <- ggplot(error_long, aes(rmse, model)) +
  geom_segment(aes(x = mode_min, xend = rmse, yend = model),
               colour = "#C8C8C8", linewidth = 0.55) +
  geom_point(shape = 21, size = 2.0, fill = "white",
             colour = "#1479FF", stroke = 0.82) +
  geom_point(data = filter(error_long, best), shape = 21,
             size = 2.35, fill = "#E54747", colour = "#E54747", stroke = 0.9) +
  geom_text(data = filter(error_long, best), aes(label = value_label),
            hjust = -0.15, size = 2.0, colour = "#E54747", fontface = "bold") +
  facet_wrap(~mode, scales = "free_x", nrow = 1) +
  scale_x_log10(expand = expansion(mult = c(0.04, 0.32))) +
  labs(x = "Cross-validated RMSE", y = NULL) +
  theme_paper +
  theme(axis.text.x = element_text(size = 6.2), axis.text.y = element_text(size = 6.5),
        strip.text = element_text(size = 6.6), panel.spacing = unit(3, "mm"))

pairs <- pairs |>
  mutate(pair = sprintf("%.4g, %.3g  ↔  %.4g, %.3g",
                        left_df_over_dp, left_gas_velocity_m_s,
                        right_df_over_dp, right_gas_velocity_m_s),
         state = factor(ifelse(btc_nonzero_state_discordant,
                               "Discordant BTC state", "Same BTC state"),
                        levels = c("Same BTC state", "Discordant BTC state")),
         mismatch_pct = 100 * relative_fdw_mismatch)
pair_long <- bind_rows(
  transmute(pairs, pair, state, mismatch_pct,
            metric = "Delta*italic(BTC)~(times*10^4)",
            value = 1e4 * larger_minus_smaller_btc),
  transmute(pairs, pair, state, mismatch_pct,
            metric = "Delta*x[99]/d[p]",
            value = larger_minus_smaller_x99_over_dp)
) |>
  mutate(pair = factor(pair, levels = rev(unique(pairs$pair))))
p6c <- ggplot(pair_long, aes(value, pair, colour = state, shape = state)) +
  geom_vline(xintercept = 0, colour = "#7A7A7A", linetype = "dashed", linewidth = 0.45) +
  geom_segment(aes(x = 0, xend = value, yend = pair), linewidth = 0.70) +
  geom_point(aes(size = mismatch_pct), fill = "white", stroke = 0.90) +
  facet_wrap(~metric, scales = "free_x", labeller = label_parsed, nrow = 1) +
  scale_colour_manual(values = c("Same BTC state" = "#1479FF",
                                 "Discordant BTC state" = "#E54747")) +
  scale_shape_manual(values = c("Same BTC state" = 21, "Discordant BTC state" = 24)) +
  scale_size_continuous(range = c(1.5, 2.7), breaks = c(1, 2, 3),
                        name = expression(Delta*(F[d]/W)~"(%)")) +
  guides(size = "none") +
  labs(x = NULL, y = expression(paste("Near-equal ", F[d]/W,
                                      " pair:  ", d[f]/d[p], ", ", u[g]))) +
  theme_paper +
  theme(legend.position = "top", legend.justification = "left",
        legend.box = "vertical", legend.text = element_text(size = 6.2),
        axis.text.y = element_text(size = 6.0), strip.text = element_text(size = 7.0),
        panel.spacing = unit(4, "mm"))
descriptor <- (tagged(p6a, "(a)") + tagged(p6c, "(b)")) /
  tagged(p6b, "(c)") + plot_layout(widths = c(1.08, 1.35), heights = c(1.35, 0.85))
export_plot(descriptor, file.path(figures, "mechanistic_descriptor_comparison"), 183, 128)

# Equal-supplied-solid-volume numerical-CT comparison across three beds.
ct_dir <- file.path(production, "equal_volume_independent_ct", "summary")
ct <- read_required(file.path(ct_dir, "equal_volume_independent_ct_metrics.csv"),
                    c("bed_seed", "size_ratio", "in_bed_supplied_volume_fraction",
                      "connectivity_loss", "kozeny_carman_resistance_increase",
                      "porosity_loss_x90_m"), "equal-volume CT metrics")
ct_long <- bind_rows(
  transmute(ct, bed_seed, size_ratio, value = 100 * in_bed_supplied_volume_fraction,
            panel = "Fine-solid volume in bed (%)"),
  transmute(ct, bed_seed, size_ratio, value = 100 * connectivity_loss,
            panel = "Connected-void loss (%)"),
  transmute(ct, bed_seed, size_ratio, value = 100 * kozeny_carman_resistance_increase,
            panel = "Resistance increase (%)"),
  transmute(ct, bed_seed, size_ratio, value = 1000 * porosity_loss_x90_m,
            panel = "Porosity-loss x90 (mm)")
) |>
  mutate(seed = factor(paste("Bed", bed_seed), levels = paste("Bed", sort(unique(bed_seed)))),
         size_label = factor(sprintf("%.2f", size_ratio), levels = c("0.10", "0.20")),
         panel = factor(panel, levels = c("Fine-solid volume in bed (%)",
                                         "Connected-void loss (%)",
                                         "Resistance increase (%)",
                                         "Porosity-loss x90 (mm)")),
         case = factor(sprintf("%s\n%.2f", bed_seed, size_ratio),
                       levels = as.vector(t(outer(sort(unique(bed_seed)), c("0.10", "0.20"), paste, sep = "\n"))))) |>
  group_by(panel) |>
  mutate(scaled = ifelse(max(value) > min(value),
                         (value - min(value)) / (max(value) - min(value)), 0.5),
         value_label = ifelse(value >= 10, sprintf("%.1f", value), sprintf("%.3f", value))) |>
  ungroup()
ct_pairs <- merge(
  ct_long |> filter(size_label == "0.10") |> select(seed, panel, small = value),
  ct_long |> filter(size_label == "0.20") |> select(seed, panel, large = value),
  by = c("seed", "panel")
)
ct_dumbbell <- ggplot(ct_long, aes(value, seed, colour = size_label, shape = size_label)) +
  geom_segment(data = ct_pairs, aes(x = small, xend = large, y = seed, yend = seed),
               inherit.aes = FALSE, colour = "#111111", linewidth = 0.72) +
  geom_point(size = 2.25, fill = "white", stroke = 0.92) +
  facet_wrap(~panel, scales = "free_x", ncol = 2) +
  scale_colour_manual(values = c("0.10" = "#1479FF", "0.20" = "#E54747"),
                      labels = c(expression(d[f]/d[p] == 0.10), expression(d[f]/d[p] == 0.20))) +
  scale_shape_manual(values = c("0.10" = 21, "0.20" = 24),
                     labels = c(expression(d[f]/d[p] == 0.10), expression(d[f]/d[p] == 0.20))) +
  labs(x = NULL, y = NULL, colour = NULL, shape = NULL) +
  theme_paper +
  theme(legend.position = "top", legend.justification = "left",
        legend.text = element_text(size = 6.5), strip.text = element_text(size = 6.7),
        axis.text.y = element_text(size = 6.7), panel.spacing = unit(3.2, "mm"))
ct_ratio <- ct_long |>
  group_by(seed, panel) |>
  summarise(ratio = value[which.min(abs(size_ratio - 0.20))] /
                      value[which.min(abs(size_ratio - 0.10))], .groups = "drop")
ct_ratio_plot <- ggplot(ct_ratio, aes(ratio, panel, colour = seed, shape = seed)) +
  geom_vline(xintercept = 1, colour = "#111111", linetype = "dashed", linewidth = 0.60) +
  geom_segment(aes(x = 1, xend = ratio, yend = panel), linewidth = 0.70,
               position = position_dodge(width = 0.48)) +
  geom_point(size = 2.0, fill = "white", stroke = 0.82,
             position = position_dodge(width = 0.48)) +
  scale_x_log10(breaks = c(0.25, 0.5, 1, 2), labels = c("0.25", "0.5", "1", "2")) +
  scale_colour_manual(values = c("Bed 401" = "#111111", "Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("401", "501", "601")) +
  scale_shape_manual(values = c(21, 22, 24), labels = c("401", "501", "601")) +
  labs(x = expression(paste("Size effect, response(0.20) / response(0.10)")),
       y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "top", legend.justification = "left",
                      axis.text.y = element_text(size = 6.3), axis.ticks.y = element_line())
ct_plot <- tagged(ct_dumbbell, "(a)") + tagged(ct_ratio_plot, "(b)") +
  plot_layout(widths = c(1.42, 0.78))
export_plot(ct_plot, file.path(ct_dir, "equal_volume_independent_ct"), 183, 92)

# Pre-breakthrough realization sensitivity and leading-cohort persistence.
seed_dir <- file.path(root, "results", "partial", "seed_variability_evolution_20260723_19p44ms")
seed_metrics <- read_required(file.path(seed_dir, "partial_seed_evolution_metrics.csv"),
                              c("elapsed_time_s", "seed_source", "metric",
                                "coefficient_of_variation"), "early-seed evolution metrics")
persistence <- read_required(file.path(seed_dir, "partial_leading_cohort_persistence.csv"),
                             c("bed_seed", "release_seed", "elapsed_time_s",
                               "adjacent_cohort_jaccard", "first_post_supply_cohort_jaccard"),
                             "leading-cohort persistence")
cv_plot <- function(seed_source, title, tag) {
  plot_data <- seed_metrics |>
    filter(.data$seed_source == .env$seed_source, elapsed_time_s >= 0.006,
           metric %in% c("in_bed_x90_m", "in_bed_xmax_m")) |>
    mutate(series = factor(metric, levels = c("in_bed_x90_m", "in_bed_xmax_m"),
                           labels = c("Population front, x₉₀", "Leading position, xₘₐₓ")))
  tagged(
    ggplot(plot_data, aes(1000 * elapsed_time_s, 100 * coefficient_of_variation,
                          colour = series, shape = series, linetype = series, group = series)) +
      geom_line(linewidth = 0.90, na.rm = TRUE) +
      geom_point(size = 1.7, fill = "white", stroke = 0.80, na.rm = TRUE) +
      scale_colour_manual(values = c("#1479FF", "#E54747")) +
      scale_shape_manual(values = c(16, 22)) + scale_linetype_manual(values = c("solid", "dashed")) +
      coord_cartesian(xlim = c(5.7, 19.8), ylim = c(0, 20.5)) +
      labs(title = title, x = NULL, y = "Coefficient of variation (%)") +
      theme_paper + theme(plot.title = element_text(hjust = 0.5, size = 9),
                          legend.position = "top", legend.text = element_text(size = 6.8)),
    tag
  ) + theme(plot.tag.position = c(0.08, 0.96))
}
overlap_plot <- function(seed_source, tag) {
  selected <- if (seed_source == "release_seed") {
    filter(persistence, bed_seed == 401)
  } else {
    filter(persistence, release_seed == 401)
  }
  overlap <- selected |>
    group_by(elapsed_time_s) |>
    summarise(adjacent = median(adjacent_cohort_jaccard, na.rm = TRUE),
              first = median(first_post_supply_cohort_jaccard, na.rm = TRUE), .groups = "drop")
  overlap_long <- bind_rows(
    transmute(overlap, elapsed_time_s, value = adjacent, series = "Adjacent-frame overlap"),
    transmute(overlap, elapsed_time_s, value = first, series = "First-to-current overlap")
  ) |>
    mutate(series = factor(series, levels = c("Adjacent-frame overlap", "First-to-current overlap")))
  tagged(
    ggplot(overlap_long, aes(1000 * elapsed_time_s, value, colour = series, shape = series,
                             linetype = series, group = series)) +
      geom_line(linewidth = 0.90, na.rm = TRUE) +
      geom_point(size = 1.7, fill = "white", stroke = 0.80, na.rm = TRUE) +
      scale_colour_manual(values = c("#0057B8", "#B51F2E")) +
      scale_shape_manual(values = c(16, 22)) + scale_linetype_manual(values = c("solid", "dashed")) +
      coord_cartesian(xlim = c(5.7, 19.8), ylim = c(-0.03, 1.03)) +
      labs(x = "Elapsed time (ms)", y = "Leading-cohort Jaccard overlap") +
      theme_paper + theme(legend.position = "bottom", legend.text = element_text(size = 6.8)),
    tag
  ) + theme(plot.tag.position = c(0.08, 0.96))
}
early_seed <- (cv_plot("release_seed", "Release-seed repeats (n = 5)", "(a)") +
                 cv_plot("packing_seed", "Packed-bed repeats (n = 3)", "(b)")) /
  (overlap_plot("release_seed", "(c)") + overlap_plot("packing_seed", "(d)"))
export_plot(early_seed, file.path(production, "early_seed_mechanism", "early_seed_mechanism"),
            183, 136)

# First-passage, common-age pathway separation, and serial penetration depth.
resolve_passage <- function(run_id) {
  candidates <- c(
    file.path(production, "early_cohort_terminal_link", "analysis_root", "cases", run_id,
              "particle_first_passage.csv"),
    file.path(production, "preterminal_complete8_wall_bands_v11_20260724", "cases", run_id,
              "particle_first_passage.csv"),
    file.path(production, "terminal_long_window_b401_r401_preflight", "cases", run_id,
              "particle_first_passage.csv"),
    file.path(production, "common_age_time_sensitivity", "age_0p0025", "cases", run_id,
              "particle_first_passage.csv")
  )
  found <- candidates[file.exists(candidates)]
  if (length(found) == 0L) stop("First-passage table is missing for ", run_id)
  found[[1]]
}
km_curve <- function(frame) {
  ordered <- frame |> arrange(residence_or_censor_time_s)
  times <- sort(unique(ordered$residence_or_censor_time_s))
  survival <- 1; rows <- data.frame(time = 0, survival = 1)
  for (time in times) {
    at_risk <- sum(ordered$residence_or_censor_time_s >= time)
    events_now <- sum(ordered$residence_or_censor_time_s == time &
                        tolower(as.character(ordered$crossed_outlet)) %in% c("true", "1"))
    if (events_now > 0 && at_risk > 0) survival <- survival * (1 - events_now / at_risk)
    rows <- bind_rows(rows, data.frame(time = time, survival = survival))
  }
  rows
}
selection_runs <- c(
  "retained-side" = "paper1_rescue_open_df0p025_ug1_b401_r401_t0p04",
  "intermediate" = "paper1_rescue_open_df0p0225_ug2_b401_r401_t0p12",
  "mobile-side" = "paper1_rescue_open_df0p02_ug3_b401_r401_t0p04"
)
survival <- bind_rows(lapply(names(selection_runs), function(label) {
  path <- resolve_passage(selection_runs[[label]])
  frame <- read_required(path, c("residence_or_censor_time_s", "crossed_outlet"),
                         paste(label, "first-passage table"))
  transform(km_curve(frame), series = label)
})) |>
  mutate(series = factor(series, levels = names(selection_runs)))
p3a <- ggplot(survival, aes(time, survival, colour = series, linetype = series,
                            group = series)) +
  geom_step(direction = "hv", linewidth = 0.90) +
  scale_colour_manual(values = c("#1479FF", "#0057B8", "#E54747")) +
  scale_linetype_manual(values = c("solid", "dashed", "dotted")) +
  coord_cartesian(ylim = c(0, 1.02)) +
  labs(x = "Residence or censoring time (s)", y = "Not-yet-crossed fraction") +
  theme_paper + theme(legend.position = c(0.25, 0.78))

effects <- read_required(file.path(tables, "open_outlet_landmark_distribution_effect_sizes.csv"),
                         c("landmark_axial_transport_efficiency_vs_unobstructed_stokes_cliffs_delta_later_crossed_vs_censored",
                           "landmark_sampled_backtracking_fraction_cliffs_delta_later_crossed_vs_censored",
                           "landmark_sampled_tortuosity_cliffs_delta_later_crossed_vs_censored"),
                         "common-age effect-size table")
effect_long <- bind_rows(
  transmute(effects, value = landmark_axial_transport_efficiency_vs_unobstructed_stokes_cliffs_delta_later_crossed_vs_censored,
            metric = "Axial efficiency"),
  transmute(effects, value = landmark_sampled_backtracking_fraction_cliffs_delta_later_crossed_vs_censored,
            metric = "Backtracking"),
  transmute(effects, value = landmark_sampled_tortuosity_cliffs_delta_later_crossed_vs_censored,
            metric = "Tortuosity")
) |> filter(is.finite(value)) |>
  mutate(metric = factor(metric, levels = c("Axial efficiency", "Backtracking", "Tortuosity")))
p3b <- ggplot(effect_long, aes(metric, value, colour = metric)) +
  geom_hline(yintercept = 0, colour = "#777777", linetype = "dashed", linewidth = 0.4) +
  geom_boxplot(width = 0.42, outlier.shape = NA, alpha = 0.15, linewidth = 0.64) +
  geom_point(position = position_jitter(width = 0.08, height = 0, seed = 401),
             shape = 21, fill = "white", size = 1.55, stroke = 0.78) +
  scale_colour_manual(values = c("#1479FF", "#E54747", "#0057B8")) +
  coord_cartesian(ylim = c(-1.05, 1.05)) +
  labs(x = NULL, y = expression(paste("Within-run Cliff's ", delta))) +
  theme_paper + theme(legend.position = "none", axis.text.x = element_text(angle = 22, hjust = 1))

coupling <- read_required(file.path(tables, "open_outlet_landmark_geometry_coupling.csv"),
                          c("efficiency_vs_clearance_over_df_spearman_rho",
                            "efficiency_vs_bed_proximity_fraction_spearman_rho",
                            "efficiency_vs_backtracking_fraction_spearman_rho",
                            "efficiency_vs_tortuosity_spearman_rho"), "common-age coupling table")
coupling_long <- bind_rows(
  transmute(coupling, value = efficiency_vs_clearance_over_df_spearman_rho, metric = "Clearance"),
  transmute(coupling, value = efficiency_vs_bed_proximity_fraction_spearman_rho, metric = "Bed proximity"),
  transmute(coupling, value = efficiency_vs_backtracking_fraction_spearman_rho, metric = "Backtracking"),
  transmute(coupling, value = efficiency_vs_tortuosity_spearman_rho, metric = "Tortuosity")
) |> filter(is.finite(value)) |>
  mutate(metric = factor(metric, levels = c("Clearance", "Bed proximity", "Backtracking", "Tortuosity")))
p3c <- ggplot(coupling_long, aes(metric, value, colour = metric)) +
  geom_hline(yintercept = 0, colour = "#777777", linetype = "dashed", linewidth = 0.4) +
  geom_boxplot(width = 0.42, outlier.shape = NA, alpha = 0.15, linewidth = 0.64) +
  geom_point(position = position_jitter(width = 0.08, height = 0, seed = 401),
             shape = 21, fill = "white", size = 1.45, stroke = 0.78) +
  scale_colour_manual(values = c("#1479FF", "#1479FF", "#E54747", "#0057B8")) +
  coord_cartesian(ylim = c(-1.05, 1.05)) +
  labs(x = NULL, y = expression(paste("Within-run Spearman ", rho, " with ", eta[x]))) +
  theme_paper + theme(legend.position = "none", axis.text.x = element_text(angle = 22, hjust = 1))

depth_runs <- c(
  "Fd/W = 44.6" = "paper1_rescue_open_df0p0225_ug1p5_b401_r401_t0p04",
  "Fd/W = 24.1" = "paper1_rescue_open_df0p025_ug1_b401_r401_t0p04"
)
thresholds <- c(0.005, 0.010, 0.015, 0.020, 0.025)
depth <- bind_rows(lapply(names(depth_runs), function(label) {
  frame <- read_required(resolve_passage(depth_runs[[label]]),
                         c("first_observed_x_m", "net_axial_displacement_m"),
                         paste(label, "penetration table"))
  terminal <- frame$first_observed_x_m + frame$net_axial_displacement_m
  data.frame(threshold_mm = 1000 * thresholds,
             fraction = vapply(thresholds, function(x) mean(terminal >= x - 1e-12, na.rm = TRUE), numeric(1)),
             series = label)
})) |> filter(fraction > 0) |>
  mutate(series = factor(series, levels = names(depth_runs)))
p3d <- ggplot(depth, aes(threshold_mm, fraction, colour = series, shape = series,
                          linetype = series, group = series)) +
  geom_line(linewidth = 0.90) + geom_point(size = 1.8) +
  scale_y_log10(limits = c(1/3000, 1.05), breaks = 10^(-3:0)) +
  scale_x_continuous(breaks = 1000 * thresholds) +
  scale_colour_manual(values = c("#0057B8", "#E54747")) +
  scale_shape_manual(values = c(16, 22)) + scale_linetype_manual(values = c("solid", "dashed")) +
  labs(x = "Penetration threshold (mm)", y = "Cumulative fraction") +
  theme_paper + theme(legend.position = c(0.76, 0.78))
first_passage <- (tagged(p3a, "(a)") + tagged(p3b, "(b)")) /
  (tagged(p3c, "(c)") + tagged(p3d, "(d)"))
export_plot(first_passage, file.path(figures, "open_outlet_first_passage_survival"), 183, 134)

# Static accessibility versus realized pore entry across three independent beds.
equal_beds <- read_required(
  file.path(production, "equal_volume_independent_beds_terminal",
            "equal_volume_independent_beds.csv"),
  c("bed_seed", "larger_to_smaller_static_route_fraction_ratio",
    "larger_to_smaller_entry_fraction_ratio",
    "larger_to_smaller_half_dp_fraction_ratio",
    "larger_to_smaller_one_dp_fraction_ratio",
    "larger_static_route_fraction", "larger_entry_fraction"),
  "equal-volume independent-bed table"
)
static_transfer <- read_required(
  file.path(production, "static_geometry_transfer_df0p2",
            "static_geometry_transfer_metrics.csv"),
  c("model", "test_bed", "is_held_out_bed", "roc_auc"),
  "static-geometry transfer table"
)
dynamic_entry <- read_required(
  file.path(production, "cross_bed_entry_mechanisms_df0p2",
            "cross_bed_entry_mechanisms.csv"),
  c("bed", "delayed_despite_contact_free_arrival_fraction",
    "returned_upstream_fraction_of_entered", "inbed_backtracking_fraction_median",
    "transverse_to_axial_path_ratio_median"),
  "cross-bed dynamic-entry table"
)
bed_levels <- sort(unique(equal_beds$bed_seed))
bed_names <- paste("Bed", bed_levels)
bed_shapes <- setNames(c(21, 22, 24), bed_names)
stage_levels <- c("Static route", "Bed entry", "0.25 dp", "0.5 dp", "1 dp", "2 dp")
survival_long <- bind_rows(
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "Static route", value = smaller_static_route_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "Bed entry", value = smaller_entry_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "0.25 dp", value = smaller_quarter_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "0.5 dp", value = smaller_half_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "1 dp", value = smaller_one_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.10", stage = "2 dp", value = smaller_two_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "Static route", value = larger_static_route_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "Bed entry", value = larger_entry_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "0.25 dp", value = larger_quarter_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "0.5 dp", value = larger_half_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "1 dp", value = larger_one_dp_fraction),
  transmute(equal_beds, bed_seed, size = "df/dp = 0.20", stage = "2 dp", value = larger_two_dp_fraction)
) |>
  mutate(seed = factor(paste("Bed", bed_seed), levels = bed_names),
         size = factor(size, levels = c("df/dp = 0.10", "df/dp = 0.20")),
         stage = factor(stage, levels = stage_levels))
p7a <- ggplot(survival_long, aes(stage, value, colour = size, shape = seed,
                                  group = interaction(seed, size))) +
  geom_line(aes(linetype = size), linewidth = 0.86) +
  geom_point(size = 1.85, fill = "white", stroke = 0.78) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  scale_shape_manual(values = bed_shapes) +
  coord_cartesian(ylim = c(0, 1.03)) +
  scale_colour_manual(values = c("df/dp = 0.10" = "#1479FF", "df/dp = 0.20" = "#E54747"),
                      labels = c("df/dp = 0.10 (n=3000/bed)",
                                 "df/dp = 0.20 (n=375/bed)")) +
  labs(x = NULL, y = "Fraction of supplied particles", colour = NULL,
       shape = NULL, linetype = NULL) +
  guides(colour = guide_legend(order = 1), linetype = guide_legend(order = 1),
         shape = guide_legend(order = 2)) +
  theme_paper + theme(legend.position = "top", legend.box = "vertical",
                      legend.margin = margin(0, 0, 0, 0), legend.spacing.y = unit(0, "mm"),
                      legend.text = element_text(size = 5.9),
                      axis.text.x = element_text(angle = 24, hjust = 1, size = 6.7))

discrimination <- bind_rows(
  transmute(equal_beds, bed_seed, source = "Static route",
            fraction = fraction_total_log_discrimination_static_route),
  transmute(equal_beds, bed_seed, source = "Route to entry",
            fraction = fraction_total_log_discrimination_route_to_entry),
  transmute(equal_beds, bed_seed, source = "Entry to 0.25 dp",
            fraction = fraction_total_log_discrimination_entry_to_0p25dp),
  transmute(equal_beds, bed_seed, source = "0.25 to 0.5 dp",
            fraction = fraction_total_log_discrimination_0p25dp_to_0p5dp),
  transmute(equal_beds, bed_seed, source = "0.5 to 1 dp",
            fraction = fraction_total_log_discrimination_0p5dp_to_1dp)
) |>
  mutate(seed = factor(paste("Bed", bed_seed), levels = bed_names),
         source = factor(source, levels = c("Static route", "Route to entry", "Entry to 0.25 dp",
                                            "0.25 to 0.5 dp", "0.5 to 1 dp")))
p7b <- ggplot(discrimination, aes(seed, 100 * fraction, fill = source)) +
  geom_col(width = 0.72, colour = "#111111", linewidth = 0.58) +
  geom_text(aes(label = ifelse(100 * fraction >= 6, sprintf("%.0f", 100 * fraction), "")),
            position = position_stack(vjust = 0.5), size = 2.15,
            colour = "white", fontface = "bold") +
  scale_fill_manual(values = c("Static route" = "#111111", "Route to entry" = "#0057B8",
                               "Entry to 0.25 dp" = "#1479FF", "0.25 to 0.5 dp" = "#F07A7A",
                               "0.5 to 1 dp" = "#E54747")) +
  labs(x = NULL, y = "Contribution to total log discrimination at 1 dp (%)", fill = NULL) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  theme_paper + theme(legend.position = "top", legend.key.width = unit(3.0, "mm"),
                      legend.margin = margin(0, 0, 0, 0), legend.spacing.y = unit(0, "mm"),
                      legend.text = element_text(size = 5.6))

held_out <- static_transfer |>
  filter(tolower(as.character(is_held_out_bed)) %in% c("true", "1"),
         model %in% c("route_capacity", "inlet_pore_distance", "combined_static_geometry")) |>
  mutate(model = factor(model,
                        levels = c("route_capacity", "inlet_pore_distance",
                                   "combined_static_geometry"),
                        labels = c("Route capacity", "Pore distance", "Combined"))) |>
  mutate(seed = factor(gsub("b", "Bed ", test_bed), levels = bed_names))
held_out <- bind_rows(
  transmute(held_out, model, seed, metric = "roc_auc", value = roc_auc),
  transmute(held_out, model, seed, metric = "brier_skill_vs_train_prevalence",
            value = brier_skill_vs_train_prevalence)
) |>
  mutate(metric = factor(metric, levels = c("roc_auc", "brier_skill_vs_train_prevalence"),
                         labels = c("ROC AUC (chance = 0.5)", "Brier skill (no skill = 0)")))
p7c_auc <- ggplot(filter(held_out, metric == "ROC AUC (chance = 0.5)"),
                  aes(value, model, colour = seed, shape = seed)) +
  geom_vline(xintercept = 0.5, colour = "#111111", linetype = "dashed", linewidth = 0.64) +
  geom_line(aes(group = model), colour = "#777777", linewidth = 0.55) +
  geom_point(size = 2.0, fill = "white", stroke = 0.85) +
  scale_colour_manual(values = c("Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("501", "601"), drop = TRUE) +
  scale_shape_manual(values = bed_shapes, labels = c("501", "601"), drop = TRUE) +
  scale_x_continuous(limits = c(0.44, 0.56), breaks = c(0.45, 0.50, 0.55)) +
  labs(x = "ROC AUC", y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "top", axis.text.y = element_text(size = 6.2))
p7c_brier <- ggplot(filter(held_out, metric == "Brier skill (no skill = 0)"),
                    aes(value, model, colour = seed, shape = seed)) +
  geom_vline(xintercept = 0, colour = "#111111", linetype = "dashed", linewidth = 0.64) +
  geom_line(aes(group = model), colour = "#777777", linewidth = 0.55) +
  geom_point(size = 2.0, fill = "white", stroke = 0.85) +
  scale_colour_manual(values = c("Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("501", "601"), drop = TRUE) +
  scale_shape_manual(values = bed_shapes, labels = c("501", "601"), drop = TRUE) +
  scale_x_continuous(limits = c(-0.016, 0.005), breaks = c(-0.015, -0.005, 0)) +
  labs(x = "Brier skill", y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "none", axis.text.y = element_blank(),
                      axis.ticks.y = element_blank())
p7c <- wrap_plots(tagged(p7c_auc, "(c)"), p7c_brier, widths = c(1.08, 0.92), guides = "collect") &
  theme(legend.position = "top")

dynamic_events <- bind_rows(
  transmute(dynamic_entry, bed, metric = "Contact-free reachable", value = 100 * contact_free_reachable_fraction,
            label = paste0(contact_free_reachable_count, "/", particle_count)),
  transmute(dynamic_entry, bed, metric = "Entered | reachable", value = 100 * entered_fraction_among_contact_free_reachable,
            label = paste0(entered_among_contact_free_reachable_count, "/", contact_free_reachable_count)),
  transmute(dynamic_entry, bed, metric = "Delayed | reachable", value = 100 * delayed_despite_contact_free_arrival_fraction,
            label = paste0(delayed_despite_contact_free_arrival_count, "/", contact_free_reachable_count)),
  transmute(dynamic_entry, bed, metric = "Returned | entered", value = 100 * returned_upstream_fraction_of_entered,
            label = paste0(round(value), "%"))
) |>
  mutate(bed_seed = as.integer(gsub("[^0-9]", "", bed)),
         seed = factor(paste("Bed", bed_seed), levels = bed_names),
         metric = factor(metric, levels = rev(c("Contact-free reachable", "Entered | reachable",
                                                "Delayed | reachable", "Returned | entered"))))
p7d_events <- ggplot(dynamic_events, aes(value, metric, colour = seed, shape = seed)) +
  geom_point(position = position_dodge(width = 0.54), size = 2.05, fill = "white", stroke = 0.85) +
  scale_colour_manual(values = c("Bed 401" = "#111111", "Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("401", "501", "601")) +
  scale_shape_manual(values = bed_shapes, labels = c("401", "501", "601")) +
  scale_x_continuous(limits = c(28, 72), breaks = c(30, 40, 50, 60, 70)) +
  labs(x = "Fraction (%)", y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "top", axis.text.y = element_text(size = 6.1))

dynamic_paths <- bind_rows(
  transmute(dynamic_entry, bed, metric = "Backtracking fraction", median = inbed_backtracking_fraction_median,
            q25 = inbed_backtracking_fraction_q25, q75 = inbed_backtracking_fraction_q75,
            q90 = inbed_backtracking_fraction_q90, n = inbed_backtracking_fraction_count),
  transmute(dynamic_entry, bed, metric = "Bed-proximity fraction", median = bed_proximity_fraction_median,
            q25 = bed_proximity_fraction_q25, q75 = bed_proximity_fraction_q75,
            q90 = bed_proximity_fraction_q90, n = bed_proximity_fraction_count)
) |>
  mutate(bed_seed = as.integer(gsub("[^0-9]", "", bed)),
         seed = factor(paste("Bed", bed_seed), levels = bed_names),
         metric = factor(metric, levels = rev(c("Backtracking fraction", "Bed-proximity fraction"))))
p7d_paths_fraction <- ggplot(dynamic_paths, aes(median, metric, colour = seed, shape = seed)) +
  geom_errorbar(aes(xmin = q25, xmax = q75), position = position_dodge(width = 0.52),
                width = 0.15, linewidth = 0.72, orientation = "y", show.legend = FALSE) +
  geom_point(position = position_dodge(width = 0.52), size = 2.0, fill = "white", stroke = 0.82,
             show.legend = FALSE) +
  geom_point(aes(x = q90), position = position_dodge(width = 0.52), shape = 124,
             size = 2.7, stroke = 0.72, show.legend = FALSE) +
  scale_colour_manual(values = c("Bed 401" = "#111111", "Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("401", "501", "601")) +
  scale_shape_manual(values = bed_shapes, labels = c("401", "501", "601")) +
  scale_x_continuous(limits = c(0, 1.04), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
  labs(x = "Median [IQR]; tick = q90", y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "none", axis.text.y = element_text(size = 6.1))

dynamic_path_ratio <- dynamic_entry |>
  transmute(bed, median = transverse_to_axial_path_ratio_median,
            q25 = transverse_to_axial_path_ratio_q25, q75 = transverse_to_axial_path_ratio_q75,
            q90 = transverse_to_axial_path_ratio_q90,
            bed_seed = as.integer(gsub("[^0-9]", "", bed))) |>
  mutate(seed = factor(paste("Bed", bed_seed), levels = bed_names))
p7d_paths_ratio <- ggplot(dynamic_path_ratio, aes(median, seed, colour = seed, shape = seed)) +
  geom_errorbar(aes(xmin = q25, xmax = q75), width = 0.18, linewidth = 0.72,
                orientation = "y", show.legend = FALSE) +
  geom_point(size = 2.0, fill = "white", stroke = 0.82, show.legend = FALSE) +
  geom_point(aes(x = q90), shape = 124, size = 2.7, stroke = 0.72, show.legend = FALSE) +
  scale_colour_manual(values = c("Bed 401" = "#111111", "Bed 501" = "#1479FF", "Bed 601" = "#E54747"),
                      labels = c("401", "501", "601")) +
  scale_shape_manual(values = bed_shapes, labels = c("401", "501", "601")) +
  scale_x_continuous(limits = c(0, 6), breaks = 0:6) +
  labs(x = "Transverse/axial ratio", y = NULL, colour = "Bed", shape = "Bed") +
  theme_paper + theme(legend.position = "none", axis.text.y = element_text(size = 6.1))

p7d_paths <- wrap_plots(p7d_paths_fraction, p7d_paths_ratio, ncol = 1, heights = c(1, 1.05))
p7d <- wrap_plots(tagged(p7d_events, "(d)"), p7d_paths, widths = c(0.92, 1.18), guides = "collect") &
  theme(legend.position = "top")
top_row <- wrap_plots(tagged(p7a, "(a)"), tagged(p7b, "(b)"), widths = c(1.22, 0.78))
bottom_row <- wrap_plots(p7c, p7d, widths = c(0.93, 1.27))
static_dynamic <- wrap_plots(top_row, bottom_row, ncol = 1, heights = c(1.0, 1.05))
export_plot(static_dynamic,
            file.path(production, "static_dynamic_entry_mechanism",
                      "static_dynamic_entry_mechanism_dense"), 183, 136)

# Outlet first-passage focusing and wall-memory mechanism.
matrix <- read_required(file.path(tables, "open_outlet_baseline_matrix.csv"),
                        c("profile_domain_y_m", "profile_domain_z_m",
                          "actual_bed_particle_diameter_m"), "baseline outlet matrix")
wall_events <- read_required(file.path(tables, "open_outlet_wall_void_first_passage_events.csv"),
                             c("df_over_dp", "first_crossing_upper_y_m",
                               "first_crossing_upper_z_m"), "wall-void event table")
condition <- read_required(file.path(tables, "open_outlet_wall_void_condition_consistency.csv"),
                           c("run_id", "wall_band_dp", "observed_wall_fraction",
                             "clean_bed_accessible_void_area_fraction"),
                           "wall-band condition table")
directional <- read_required(file.path(tables, "open_outlet_directional_wall_enrichment_primary.csv"),
                             c("wall", "wall_band_dp", "clean_bed_void_normalized_enrichment"),
                             "directional enrichment table")
memory <- read_required(file.path(tables, "open_outlet_release_position_memory_events.csv"),
                        c("first_saved_nearest_wall", "first_crossing_nearest_confining_wall"),
                        "release-position memory table")
wall_result <- jsonlite::fromJSON(file.path(tables, "open_outlet_wall_void_area_enrichment.json"),
                                  simplifyVector = TRUE)
multi <- jsonlite::fromJSON(file.path(tables, "open_outlet_top_lid_multiframe_persistence.json"),
                            simplifyVector = TRUE)
width_mm <- 1000 * matrix$profile_domain_y_m[[1]]
height_mm <- 1000 * matrix$profile_domain_z_m[[1]]
band_mm <- 1000 * matrix$actual_bed_particle_diameter_m[[1]]
event_sizes <- sort(unique(wall_events$df_over_dp))
event_cols <- setNames(c("#1479FF", "#1479FF", "#0057B8", "#111111", "#E54747"),
                       as.character(event_sizes))
p8a <- ggplot(wall_events,
              aes(1000 * first_crossing_upper_y_m, 1000 * first_crossing_upper_z_m,
                  colour = factor(df_over_dp))) +
  annotate("rect", xmin = 0, xmax = width_mm, ymin = 0, ymax = height_mm,
           fill = "#EAF4F8", colour = "#111111", linewidth = 0.64) +
  annotate("rect", xmin = band_mm, xmax = width_mm - band_mm,
           ymin = band_mm, ymax = height_mm - band_mm,
           fill = NA, colour = "#111111", linetype = "dashed", linewidth = 0.90) +
  geom_point(size = 1.9, stroke = 0.72) +
  scale_colour_manual(values = event_cols,
                      labels = paste0("d[f]/d[p] = ", event_sizes)) +
  coord_equal(xlim = c(0, width_mm), ylim = c(0, height_mm), expand = FALSE) +
  labs(x = "Outlet coordinate, y (mm)", y = "Outlet coordinate, z (mm)", colour = NULL) +
  theme_paper + theme(legend.position = c(0.52, 0.52), legend.text = element_text(size = 5.8),
                      legend.key.height = unit(2.3, "mm"))

primary <- wall_result$primary_bands |>
  transmute(wall_band_dp, clean = clean_bed_accessible_void_area_fraction,
            observed = observed_wall_fraction)
wall_pair <- condition |>
  transmute(run_id, band = factor(wall_band_dp, levels = c(0.5, 1.0),
                                  labels = c("0.5 dp", "1 dp")),
            clean = clean_bed_accessible_void_area_fraction,
            observed = observed_wall_fraction)
wall_pair <- bind_rows(
  transmute(wall_pair, run_id, band, source = "clean", fraction = clean),
  transmute(wall_pair, run_id, band, source = "observed", fraction = observed)
)
primary <- primary |>
  mutate(band = factor(wall_band_dp, levels = c(0.5, 1.0), labels = c("0.5 dp", "1 dp")))
primary_long <- bind_rows(
  transmute(primary, band, source = "clean", fraction = clean),
  transmute(primary, band, source = "observed", fraction = observed)
)
p8b <- ggplot(wall_pair, aes(fraction, band, group = interaction(run_id, band))) +
  geom_line(colour = "#CDD2D6", linewidth = 0.4, position = position_jitter(height = 0.08, seed = 401)) +
  geom_point(aes(shape = source, colour = source), size = 1.2,
             position = position_jitter(height = 0.08, seed = 401), alpha = 0.72) +
  geom_line(data = primary_long, aes(fraction, band, group = band), inherit.aes = FALSE,
            colour = "#555E65", linewidth = 0.85) +
  geom_point(data = primary_long, aes(fraction, band, shape = source, colour = source),
             inherit.aes = FALSE, size = 2.5, stroke = 0.90) +
  scale_colour_manual(values = c(clean = "#1479FF", observed = "#0057B8"),
                      labels = c(clean = "Clean accessible void", observed = "First passages")) +
  scale_shape_manual(values = c(clean = 22, observed = 21),
                     labels = c(clean = "Clean accessible void", observed = "First passages")) +
  coord_cartesian(xlim = c(0, 1.02)) +
  labs(x = "Outlet-void or first-passage fraction", y = "Distance from any wall") +
  theme_paper + theme(legend.position = "bottom", legend.text = element_text(size = 6.1))

directional <- directional |>
  mutate(wall = factor(wall, levels = c("z_high", "z_low", "y_high", "y_low"),
                       labels = c("z high", "z low", "y high", "y low")),
         band = factor(wall_band_dp, levels = c(0.5, 1.0), labels = c("0.5 dp", "1 dp")))
p8c <- ggplot(directional, aes(clean_bed_void_normalized_enrichment, wall,
                               colour = band, shape = band)) +
  geom_vline(xintercept = 1, colour = "#777777", linetype = "dashed", linewidth = 0.64) +
  geom_point(position = position_dodge(width = 0.34), size = 2.1, stroke = 0.80) +
  scale_x_log10(breaks = c(1, 2, 5, 10, 20)) +
  scale_colour_manual(values = c("#E54747", "#1479FF")) +
  scale_shape_manual(values = c(16, 15)) +
  labs(x = "Directional enrichment", y = "Nearest confining wall") +
  theme_paper + theme(legend.position = c(0.67, 0.34))

wall_order <- c("z_high", "z_low", "y_high", "y_low")
transition <- as.data.frame(table(
  factor(memory$first_saved_nearest_wall, levels = wall_order),
  factor(memory$first_crossing_nearest_confining_wall, levels = wall_order)
))
names(transition) <- c("first", "outlet", "count")
transition$first <- factor(transition$first, levels = wall_order,
                           labels = c("z+", "z-", "y+", "y-"))
transition$outlet <- factor(transition$outlet, levels = wall_order,
                            labels = c("z+", "z-", "y+", "y-"))
p8d <- ggplot(transition, aes(outlet, first, fill = count)) +
  geom_tile(colour = "white", linewidth = 0.74) + geom_text(aes(label = count), size = 2.5) +
  scale_fill_gradient(low = "#F2F6FA", high = "#1479FF") +
  labs(x = "Outlet wall", y = "First-saved wall", fill = "Events") +
  theme_paper + theme(legend.position = "right")

top <- multi$top_lid_endpoint; other <- multi$other_endpoint
persistence_bar <- data.frame(
  scale = factor(rep(c("Within 1 dp", "Within 1 df"), each = 2),
                 levels = c("Within 1 dp", "Within 1 df")),
  endpoint = factor(rep(c("z-high endpoint", "Other endpoint"), 2),
                    levels = c("z-high endpoint", "Other endpoint")),
  fraction = c(top$events_with_at_least_4_consecutive_recent_pre_frames_within_1dp / top$event_count,
               other$events_with_at_least_4_consecutive_recent_pre_frames_within_1dp / other$event_count,
               top$events_with_at_least_4_consecutive_recent_pre_frames_within_1df / top$event_count,
               other$events_with_at_least_4_consecutive_recent_pre_frames_within_1df / other$event_count),
  label = c(sprintf("%d/%d", top$events_with_at_least_4_consecutive_recent_pre_frames_within_1dp,
                    top$event_count),
            sprintf("%d/%d", other$events_with_at_least_4_consecutive_recent_pre_frames_within_1dp,
                    other$event_count),
            sprintf("%d/%d", top$events_with_at_least_4_consecutive_recent_pre_frames_within_1df,
                    top$event_count),
            sprintf("%d/%d", other$events_with_at_least_4_consecutive_recent_pre_frames_within_1df,
                    other$event_count))
)
p8e <- ggplot(persistence_bar, aes(scale, fraction, fill = endpoint)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65) +
  geom_text(aes(label = label), position = position_dodge(width = 0.72),
            vjust = -0.35, size = 2.15) +
  scale_fill_manual(values = c("#111111", "#B9D8EA")) +
  coord_cartesian(ylim = c(0, 1.08)) +
  labs(x = expression(paste(">=4 consecutive saved frames")), y = "Event fraction") +
  theme_paper + theme(legend.position = "bottom", legend.text = element_text(size = 6.0))
wall_void <- (tagged(p8a, "(a)") + tagged(p8b, "(b)") + tagged(p8c, "(c)")) /
  (tagged(p8d, "(d)") + tagged(p8e, "(e)") + plot_spacer()) +
  plot_layout(widths = c(1.05, 1.0, 1.0), heights = c(1.0, 0.82))
export_plot(wall_void, file.path(figures, "open_outlet_wall_void_mechanism"), 183, 125)

# Independent numerical checks for the four completed headline mechanism chains.
stage_dir <- file.path(production, "stagewise_penetration_equal_count")
stage_table <- read_required(
  file.path(stage_dir, "stagewise_penetration_selection.csv"),
  c("run_id", "df_over_dp", "stage_order", "stage", "particle_count",
    "fraction_of_supplied", "supplied_count"), "stagewise mechanism table"
)
stage_summary <- read_json_required(
  file.path(stage_dir, "stagewise_penetration_selection.json"),
  "stagewise mechanism summary"
)
stage_small <- stage_table[stage_table$df_over_dp == 0.1, ]
stage_large <- stage_table[stage_table$df_over_dp == 0.2, ]
stage_small <- stage_small[order(stage_small$stage_order), ]
stage_large <- stage_large[order(stage_large$stage_order), ]
stage_ratio <- stage_large$fraction_of_supplied / stage_small$fraction_of_supplied
reported_stage_ratio <- unlist(
  stage_summary$pair_comparison$larger_to_smaller_stage_fraction_ratio,
  use.names = FALSE
)

static_dir <- file.path(production, "static_geometry_transfer_df0p2")
static_table <- read_required(
  file.path(static_dir, "static_geometry_transfer_metrics.csv"),
  c("model", "test_bed", "is_held_out_bed", "roc_auc",
    "brier_skill_vs_train_prevalence"), "static-geometry mechanism table"
)
static_summary <- read_json_required(
  file.path(static_dir, "static_geometry_transfer_summary.json"),
  "static-geometry mechanism summary"
)
static_held <- static_table[
  static_table$model == "combined_static_geometry" &
    tolower(as.character(static_table$is_held_out_bed)) %in% c("true", "1"),
]

ct_summary <- read_json_required(
  file.path(ct_dir, "equal_volume_independent_ct_summary.json"),
  "equal-volume CT mechanism summary"
)
ct_paired <- read_required(
  file.path(ct_dir, "equal_volume_independent_ct_paired.csv"),
  c("bed_seed", "small_to_large_in_bed_supplied_volume_fraction_ratio",
    "small_to_large_connectivity_loss_ratio",
    "small_to_large_kozeny_carman_resistance_increase_ratio",
    "small_to_large_porosity_loss_x90_m_ratio",
    "small_exceeds_large_in_bed_supplied_volume_fraction",
    "small_exceeds_large_connectivity_loss",
    "small_exceeds_large_kozeny_carman_resistance_increase",
    "small_exceeds_large_porosity_loss_x90_m"), "equal-volume CT paired table"
)
ct_ratio_columns <- c(
  "small_to_large_in_bed_supplied_volume_fraction_ratio",
  "small_to_large_connectivity_loss_ratio",
  "small_to_large_kozeny_carman_resistance_increase_ratio",
  "small_to_large_porosity_loss_x90_m_ratio"
)
ct_reported_means <- vapply(
  ct_ratio_columns,
  function(name) as.numeric(ct_summary$paired_ratio_statistics[[name]]$mean),
  numeric(1)
)
ct_recomputed_means <- vapply(ct_paired[ct_ratio_columns], mean, numeric(1))

terminal_dir <- file.path(production, "terminal_zero_breakthrough_pair")
terminal_summary <- read_json_required(
  file.path(terminal_dir, "terminal_zero_breakthrough_pair_summary.json"),
  "terminal zero-breakthrough mechanism summary"
)
terminal_survival <- read_required(
  file.path(terminal_dir, "terminal_zero_breakthrough_pair_stage_survival.csv"),
  c("case", "threshold_m", "particle_count_at_or_beyond", "cumulative_fraction",
    "conditional_fraction_from_previous_stage"), "terminal survival table"
)
terminal_pathway <- read_required(
  file.path(terminal_dir, "terminal_zero_breakthrough_pair_pathway_metrics.csv"),
  c("case", "metric", "deep_particle_count", "shallow_particle_count",
    "deep_median", "shallow_median", "deep_to_shallow_median_ratio"),
  "terminal pathway table"
)
terminal_grouped <- split(terminal_survival, terminal_survival$case)
terminal_count_denominator <- as.numeric(terminal_summary$comparability$particle_count)

mechanism_checks <- list(
  k1_two_equal_count_cases = length(unique(stage_table$run_id)) == 2L &&
    all(stage_table$supplied_count == 3000),
  k1_stage_counts_close_to_fractions = all(abs(
    stage_table$particle_count / stage_table$supplied_count - stage_table$fraction_of_supplied
  ) <= 1e-12),
  k1_exact_eight_stages_per_case = nrow(stage_small) == 8L && nrow(stage_large) == 8L,
  k1_stage_names_align = identical(as.character(stage_small$stage), as.character(stage_large$stage)),
  k1_nonzero_reported_ratios_match = all(abs(
    stage_ratio[is.finite(stage_ratio)] - reported_stage_ratio[is.finite(stage_ratio)]
  ) <= 1e-12),
  k1_outlet_is_zero_in_both_cases = all(stage_table$particle_count[stage_table$stage == "crossed physical outlet"] == 0L),
  k2_three_beds_present = length(unique(static_table$test_bed)) == 3L,
  k2_two_held_out_combined_beds = nrow(static_held) == 2L,
  k2_auc_min_matches = nearly_equal(min(static_held$roc_auc), static_summary$combined_static_geometry_held_out_auc_min),
  k2_auc_mean_matches = nearly_equal(mean(static_held$roc_auc), static_summary$combined_static_geometry_held_out_auc_mean),
  k2_auc_max_matches = nearly_equal(max(static_held$roc_auc), static_summary$combined_static_geometry_held_out_auc_max),
  k2_all_auc_within_0p1_of_chance = all(abs(static_held$roc_auc - 0.5) <= 0.1),
  k2_all_brier_skill_nonpositive = all(static_held$brier_skill_vs_train_prevalence <= 0),
  k3_three_independent_beds = nrow(ct_paired) == 3L && length(unique(ct_paired$bed_seed)) == 3L,
  k3_all_four_response_directions_agree = all(tolower(as.character(unlist(
    ct_paired[c("small_exceeds_large_in_bed_supplied_volume_fraction",
                "small_exceeds_large_connectivity_loss",
                "small_exceeds_large_kozeny_carman_resistance_increase",
                "small_exceeds_large_porosity_loss_x90_m")], use.names = FALSE
  ))) %in% c("true", "1")),
  k3_ratio_means_match = all(abs(ct_recomputed_means - ct_reported_means) <= 1e-12),
  k3_metric_rows_are_complete = nrow(ct) == 6L && all(table(ct$bed_seed) == 2L),
  k3_loaded_masks_reach_outlet = all(tolower(as.character(ct$combined_reaches_outlet)) %in% c("true", "1")),
  k4_two_matched_terminal_cases = length(unique(terminal_survival$case)) == 2L &&
    isTRUE(terminal_summary$comparability$same_bed_sha256) &&
    isTRUE(terminal_summary$comparability$same_saved_timesteps),
  k4_survival_counts_close = all(abs(
    terminal_survival$particle_count_at_or_beyond / terminal_count_denominator -
      terminal_survival$cumulative_fraction
  ) <= 1e-12),
  k4_survival_is_monotone = all(vapply(
    terminal_grouped,
    function(x) all(diff(x$cumulative_fraction[order(x$threshold_m)]) <= 1e-12),
    logical(1)
  )),
  k4_conditional_survival_recomputes = all(vapply(
    terminal_grouped,
    function(x) {
      x <- x[order(x$threshold_m), ]
      expected <- c(x$cumulative_fraction[[1]], x$cumulative_fraction[-1] / x$cumulative_fraction[-nrow(x)])
      all(abs(expected - x$conditional_fraction_from_previous_stage) <= 1e-12)
    },
    logical(1)
  )),
  k4_pathway_counts_close = all(
    terminal_pathway$deep_particle_count + terminal_pathway$shallow_particle_count == terminal_count_denominator
  ),
  k4_pathway_ratios_recompute = all(abs(
    terminal_pathway$deep_median / terminal_pathway$shallow_median -
      terminal_pathway$deep_to_shallow_median_ratio
  ) <= 1e-12),
  k4_btc_is_zero_in_both_cases = nrow(terminal_summary$cases) == 2L &&
    all(terminal_summary$cases$btc_final == 0)
)
mechanism_all_checks_passed <- all(unlist(mechanism_checks, use.names = FALSE))
if (!mechanism_all_checks_passed) {
  failed <- names(mechanism_checks)[!unlist(mechanism_checks, use.names = FALSE)]
  stop("completed mechanism R validation failed: ", paste(failed, collapse = ", "))
}
mechanism_validation <- list(
  schema_version = 1L,
  status = "complete_mechanisms_r_validation",
  backend = "R_only",
  terminal_mode = TRUE,
  mechanism_ids = c("K1", "K2", "K3", "K4"),
  check_count = length(mechanism_checks),
  checks = mechanism_checks,
  all_checks_passed = mechanism_all_checks_passed,
  input_sha256 = lapply(list(
    k1_stagewise_table = file.path(stage_dir, "stagewise_penetration_selection.csv"),
    k1_stagewise_summary = file.path(stage_dir, "stagewise_penetration_selection.json"),
    k2_static_geometry_table = file.path(static_dir, "static_geometry_transfer_metrics.csv"),
    k2_static_geometry_summary = file.path(static_dir, "static_geometry_transfer_summary.json"),
    k3_ct_metrics = file.path(ct_dir, "equal_volume_independent_ct_metrics.csv"),
    k3_ct_paired = file.path(ct_dir, "equal_volume_independent_ct_paired.csv"),
    k3_ct_summary = file.path(ct_dir, "equal_volume_independent_ct_summary.json"),
    k4_stage_survival = file.path(terminal_dir, "terminal_zero_breakthrough_pair_stage_survival.csv"),
    k4_pathway_metrics = file.path(terminal_dir, "terminal_zero_breakthrough_pair_pathway_metrics.csv"),
    k4_summary = file.path(terminal_dir, "terminal_zero_breakthrough_pair_summary.json")
  ), source_record),
  recomputed = list(
    k1_finite_stage_ratio = stage_ratio[is.finite(stage_ratio)],
    k2_combined_static_geometry_held_out_auc = static_held$roc_auc,
    k3_paired_ratio_means = as.list(ct_recomputed_means),
    k4_terminal_survival_rows = nrow(terminal_survival),
    k4_pathway_metric_rows = nrow(terminal_pathway),
    k4_survival = lapply(seq_len(nrow(terminal_survival)), function(i) list(
      case = terminal_survival$case[[i]],
      threshold_m = terminal_survival$threshold_m[[i]],
      particle_count_at_or_beyond = terminal_survival$particle_count_at_or_beyond[[i]],
      cumulative_fraction = terminal_survival$cumulative_fraction[[i]],
      conditional_fraction_from_previous_stage =
        terminal_survival$conditional_fraction_from_previous_stage[[i]]
    )),
    k4_pathway_ratios = lapply(seq_len(nrow(terminal_pathway)), function(i) list(
      case = terminal_pathway$case[[i]],
      metric = terminal_pathway$metric[[i]],
      deep_particle_count = terminal_pathway$deep_particle_count[[i]],
      shallow_particle_count = terminal_pathway$shallow_particle_count[[i]],
      deep_to_shallow_median_ratio = terminal_pathway$deep_to_shallow_median_ratio[[i]]
    ))
  ),
  scope = paste(
    "R independently recomputes the completed K1--K4 headline quantities from frozen CSV tables.",
    "The checks remain descriptive at the stated bed/case level and add no population inference,",
    "pressure-field solution, or between-frame trajectory reconstruction."
  )
)
validation_dir <- file.path(production, "validation_summary")
dir.create(validation_dir, recursive = TRUE, showWarnings = FALSE)
jsonlite::write_json(
  mechanism_validation,
  file.path(validation_dir, "completed_mechanisms_r_validation.json"),
  pretty = TRUE, auto_unbox = TRUE, digits = 16
)

message("Rendered seven completed mechanism figures and passed 25 K1--K4 R checks.")
