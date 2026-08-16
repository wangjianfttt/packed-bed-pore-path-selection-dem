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
  "complete", "interim_high_loading_ct_temporal_scan.csv"
)
out_dir <- if (length(args) >= 2) args[[2]] else file.path(
  "results", "partial", "high_loading_ct_temporal_scan_20260801",
  "complete", "figure"
)
kinematics_csv <- if (length(args) >= 3) args[[3]] else NA_character_
mode <- if (length(args) >= 4) args[[4]] else "preterminal"
if (!mode %in% c("preterminal", "terminal")) {
  stop("mode must be preterminal or terminal")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

raw <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
required_columns <- c(
  "case_id", "source_timestep", "physical_time_s",
  "source_frame_fine_particle_count", "void_fraction_loss_phase_median",
  "void_fraction_loss_phase_min", "void_fraction_loss_phase_max",
  "void_fraction_loss_phase_span", "euler_grid_phase_stable",
  "interface_grid_phase_stable", "grid_phase_decision",
  "topology_json_sha256", "grid_phase_json_sha256", "grid_phase_csv_sha256"
)
missing_columns <- setdiff(required_columns, names(raw))
if (length(missing_columns) > 0) {
  stop("Missing source columns: ", paste(missing_columns, collapse = ", "))
}

case_map <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = "df/dp = 0.10",
  "paper1_clogging_df0p2_ug0p5_n30000" = "df/dp = 0.20"
)
profile <- if (mode == "terminal") {
  dynamic_counts <- table(raw$case_id)
  if (nrow(raw) != 204L ||
      !setequal(names(dynamic_counts), names(case_map)) ||
      any(as.integer(dynamic_counts[names(case_map)]) != 102L) ||
      is.na(kinematics_csv)) {
    stop("Terminal scan requires 204 frames, 102 per case, and paired kinematics")
  }
  kinematics <- read.csv(kinematics_csv, stringsAsFactors = FALSE)
  if (!all(c("case_id", "net_packed_count_change") %in% names(kinematics)) ||
      !setequal(kinematics$case_id, names(case_map))) {
    stop("Invalid terminal paired particle-kinematics case table")
  }
  packed_changes <- setNames(
    as.integer(kinematics$net_packed_count_change), kinematics$case_id
  )
  p1_id <- names(case_map)[[1]]
  p2_id <- names(case_map)[[2]]
  final_time_ms <- tapply(raw$physical_time_s * 1e3, raw$case_id, max)
  list(
    name = "complete_terminal_204frame",
    counts = setNames(c(102L, 102L), names(case_map)),
    final_steps = setNames(c(25125000L, 12562500L), names(case_map)),
    postfeed_rows = sum(
      raw$case_id == p2_id & raw$source_frame_fine_particle_count == 30000
    ),
    postfeed_final_time_ms = unname(final_time_ms[[p2_id]]),
    df0p1_postfeed_rows = sum(
      raw$case_id == p1_id & raw$source_frame_fine_particle_count == 30000
    ),
    df0p1_postfeed_final_time_ms = unname(final_time_ms[[p1_id]]),
    df0p1_net_packed_count_change = packed_changes[[p1_id]],
    df0p2_net_packed_count_change = packed_changes[[p2_id]],
    x_upper_ms = 110,
    output_stem = "terminal_high_loading_ct_temporal_diagnostic",
    caption_status = paste(
      "Complete terminal CT scan; particle-ID and exact sphere--slab balances",
      "separate continued bed admission from fixed-inventory compaction."
    )
  )
} else if (nrow(raw) == 125L) {
  list(
    name = "complete_125frame",
    counts = c(
      "paper1_clogging_df0p1_ug0p5_n30000" = 58L,
      "paper1_clogging_df0p2_ug0p5_n30000" = 67L
    ),
    final_steps = c(
      "paper1_clogging_df0p1_ug0p5_n30000" = 14250000,
      "paper1_clogging_df0p2_ug0p5_n30000" = 8250000
    ),
    postfeed_rows = 7L,
    postfeed_final_time_ms = 33,
    df0p1_postfeed_rows = 0L,
    df0p1_postfeed_final_time_ms = NA_real_,
    df0p1_net_packed_count_change = NA_integer_,
    df0p2_net_packed_count_change = NA_integer_,
    x_upper_ms = 60,
    output_stem = "complete_high_loading_ct_temporal_diagnostic",
    caption_status = "Complete preterminal CT scan; terminal P4 interpretation awaits the parent DEM endpoints."
  )
} else if (nrow(raw) >= 145L) {
  dynamic_counts <- table(raw$case_id)
  if (!all(names(case_map) %in% names(dynamic_counts)) ||
      dynamic_counts[[names(case_map)[[1]]]] < 66L ||
      dynamic_counts[[names(case_map)[[2]]]] < 79L) {
    stop("Extended scan is below the verified 145-frame baseline")
  }
  if (!is.na(kinematics_csv)) {
    kinematics <- read.csv(kinematics_csv, stringsAsFactors = FALSE)
    if (!all(c("case_id", "net_packed_count_change") %in% names(kinematics)) ||
        !setequal(kinematics$case_id, names(case_map))) {
      stop("Invalid paired particle-kinematics case table")
    }
    packed_changes <- setNames(
      as.integer(kinematics$net_packed_count_change), kinematics$case_id
    )
  } else if (nrow(raw) == 145L) {
    packed_changes <- c(
      "paper1_clogging_df0p1_ug0p5_n30000" = 1172L,
      "paper1_clogging_df0p2_ug0p5_n30000" = 548L
    )
  } else {
    stop("Extended scans beyond 145 frames require the paired kinematics case CSV")
  }
  p1_id <- names(case_map)[[1]]
  p2_id <- names(case_map)[[2]]
  final_time_ms <- tapply(raw$physical_time_s * 1e3, raw$case_id, max)
  list(
    name = paste0("extended_", nrow(raw), "frame"),
    counts = setNames(as.integer(dynamic_counts[names(case_map)]), names(case_map)),
    final_steps = tapply(raw$source_timestep, raw$case_id, max)[names(case_map)],
    postfeed_rows = sum(
      raw$case_id == p2_id & raw$source_frame_fine_particle_count == 30000
    ),
    postfeed_final_time_ms = unname(final_time_ms[[p2_id]]),
    df0p1_postfeed_rows = sum(
      raw$case_id == p1_id & raw$source_frame_fine_particle_count == 30000
    ),
    df0p1_postfeed_final_time_ms = unname(final_time_ms[[p1_id]]),
    df0p1_net_packed_count_change = packed_changes[[p1_id]],
    df0p2_net_packed_count_change = packed_changes[[p2_id]],
    x_upper_ms = ceiling(max(final_time_ms) / 10) * 10,
    output_stem = if (nrow(raw) == 145L) {
      "extended_145frame_high_loading_ct_temporal_diagnostic"
    } else {
      paste0("current_", nrow(raw), "frame_high_loading_ct_temporal_diagnostic")
    },
    caption_status = paste0(
      if (nrow(raw) == 145L) "Extended " else "Current ", nrow(raw),
      "-frame preterminal CT scan; terminal P4 interpretation awaits the parent DEM endpoints."
    )
  )
} else {
  stop("Expected the fixed 125-frame scan or an extension of at least 145 frames; found ", nrow(raw))
}
expected_counts <- profile$counts
expected_spacing <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 250000,
  "paper1_clogging_df0p2_ug0p5_n30000" = 125000
)
expected_terminal_steps <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 25125000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 12562500L
)

if (!setequal(unique(raw$case_id), names(case_map))) {
  stop("Expected the two fixed high-loading cases")
}
for (case_id in names(case_map)) {
  one <- raw[raw$case_id == case_id, , drop = FALSE]
  one <- one[order(one$source_timestep), , drop = FALSE]
  if (nrow(one) != expected_counts[[case_id]]) {
    stop("Unexpected frame count for ", case_id, ": ", nrow(one))
  }
  differences <- diff(one$source_timestep)
  exact_terminal_tail <-
    one$source_timestep[[nrow(one)]] == expected_terminal_steps[[case_id]] &&
    all(differences[-length(differences)] == expected_spacing[[case_id]]) &&
      differences[[length(differences)]] > 0L &&
      differences[[length(differences)]] < expected_spacing[[case_id]]
  spacing_ok <- if (mode == "terminal") {
    exact_terminal_tail
  } else {
    all(differences == expected_spacing[[case_id]]) || exact_terminal_tail
  }
  if (one$source_timestep[[1]] != 0 ||
      one$source_timestep[[nrow(one)]] != profile$final_steps[[case_id]] ||
      !spacing_ok) {
    stop("Incomplete or nonuniform saved-frame sequence for ", case_id)
  }
}

df <- raw |>
  mutate(
    case_label = factor(unname(case_map[case_id]), levels = unname(case_map)),
    time_ms = physical_time_s * 1e3,
    fines_k = source_frame_fine_particle_count / 1e3,
    loss_median_scaled = void_fraction_loss_phase_median * 1e4,
    loss_min_scaled = void_fraction_loss_phase_min * 1e4,
    loss_max_scaled = void_fraction_loss_phase_max * 1e4,
    euler_grid_phase_stable = as.logical(euler_grid_phase_stable),
    interface_grid_phase_stable = as.logical(interface_grid_phase_stable)
  ) |>
  arrange(case_label, source_timestep)

if (any(!is.finite(df$loss_median_scaled)) || any(df$loss_min_scaled < -1e-11)) {
  stop("Invalid void-fraction loss values")
}

first_positive <- df |>
  group_by(case_label) |>
  filter(void_fraction_loss_phase_min > 0) |>
  slice_min(source_timestep, n = 1, with_ties = FALSE) |>
  ungroup()
if (nrow(first_positive) != 2L) {
  stop("Both cases must contain a positive phase-envelope saved frame")
}

df0p2_postfeed <- df |>
  filter(as.character(case_label) == "df/dp = 0.20", source_frame_fine_particle_count == 30000) |>
  arrange(source_timestep)
if (nrow(df0p2_postfeed) != profile$postfeed_rows ||
    df0p2_postfeed$time_ms[[1]] != 30 ||
    df0p2_postfeed$time_ms[[nrow(df0p2_postfeed)]] != profile$postfeed_final_time_ms) {
  stop("Unexpected df/dp=0.20 post-feed saved-frame sequence")
}
postfeed_growth_pct <- 100 * (
  df0p2_postfeed$loss_median_scaled[[nrow(df0p2_postfeed)]] /
    df0p2_postfeed$loss_median_scaled[[1]] - 1
)
postfeed_duration_ms <- profile$postfeed_final_time_ms - 30
df0p1_postfeed <- df |>
  filter(as.character(case_label) == "df/dp = 0.10",
         source_frame_fine_particle_count == 30000) |>
  arrange(source_timestep)
if (nrow(df0p1_postfeed) != profile$df0p1_postfeed_rows ||
    (profile$df0p1_postfeed_rows > 0 &&
     (abs(df0p1_postfeed$time_ms[[1]] - 60) > 1e-9 ||
      abs(df0p1_postfeed$time_ms[[nrow(df0p1_postfeed)]] -
          profile$df0p1_postfeed_final_time_ms) > 1e-9))) {
  stop("Unexpected df/dp=0.10 post-feed saved-frame sequence")
}
df0p1_postfeed_growth_pct <- if (nrow(df0p1_postfeed) > 0) {
  100 * (
    df0p1_postfeed$loss_median_scaled[[nrow(df0p1_postfeed)]] /
      df0p1_postfeed$loss_median_scaled[[1]] - 1
  )
} else {
  NA_real_
}
df0p1_postfeed_duration_ms <- profile$df0p1_postfeed_final_time_ms - 60

stability <- bind_rows(
  df |> transmute(case_label, time_ms, metric = "Interface exponent", stable = interface_grid_phase_stable),
  df |> transmute(case_label, time_ms, metric = "Euler characteristic", stable = euler_grid_phase_stable)
) |>
  mutate(
    row_label = factor(
      paste(case_label, metric, sep = "   |   "),
      levels = rev(c(
        "df/dp = 0.10   |   Euler characteristic",
        "df/dp = 0.10   |   Interface exponent",
        "df/dp = 0.20   |   Euler characteristic",
        "df/dp = 0.20   |   Interface exponent"
      ))
    ),
    state = factor(ifelse(stable, "Stable", "Phase-sensitive"),
                   levels = c("Stable", "Phase-sensitive"))
  )

palette <- c(
  ink = "#252525", muted = "#6F7478", case1 = "#238B8E", case2 = "#7B6BA8",
  case1_fill = "#BFE3DF", case2_fill = "#D8D0E8", stable = "#4575B4",
  sensitive = "#D97757", guide = "#A85D45"
)
case_colours <- c("df/dp = 0.10" = palette[["case1"]], "df/dp = 0.20" = palette[["case2"]])
case_fills <- c("df/dp = 0.10" = palette[["case1_fill"]], "df/dp = 0.20" = palette[["case2_fill"]])

theme_paper <- function(base_size = 7, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks = element_line(linewidth = 0.35, colour = palette[["ink"]]),
      axis.ticks.length = grid::unit(1.5, "mm"),
      axis.title = element_text(size = 7.2, colour = palette[["ink"]]),
      axis.text = element_text(size = 6.4, colour = palette[["ink"]]),
      plot.title = element_text(size = 8.1, face = "bold", colour = palette[["ink"]]),
      plot.subtitle = element_text(size = 6.5, colour = palette[["muted"]], margin = margin(b = 4)),
      plot.caption = element_text(size = 5.7, colour = palette[["muted"]], hjust = 0),
      plot.tag = element_text(size = 8, face = "bold", colour = palette[["ink"]]),
      legend.position = "bottom", legend.title = element_blank(),
      legend.text = element_text(size = 6.2),
      legend.key.width = grid::unit(5, "mm"),
      panel.grid = element_blank(), plot.margin = margin(5, 6, 4, 5)
    )
}

y_upper <- max(df$loss_max_scaled) * 1.10
first_positive <- first_positive |>
  mutate(
    label_y = ifelse(as.character(case_label) == "df/dp = 0.20", 0.62, 0.20),
    label_hjust = ifelse(as.character(case_label) == "df/dp = 0.20", 1.12, -0.12)
  )
response_layers <- list(
  geom_ribbon(aes(ymin = loss_min_scaled, ymax = loss_max_scaled, fill = case_label),
              alpha = 0.50, colour = NA),
  geom_line(aes(y = loss_median_scaled, colour = case_label), linewidth = 0.68),
  geom_point(aes(y = loss_median_scaled, colour = case_label), size = 0.75, alpha = 0.75),
  scale_colour_manual(values = case_colours),
  scale_fill_manual(values = case_fills),
  scale_y_continuous(limits = c(0, y_upper), expand = expansion(mult = c(0, 0.02)))
)

p_a <- ggplot(df, aes(x = time_ms)) + response_layers +
  geom_point(data = first_positive, aes(y = loss_median_scaled, colour = case_label),
             shape = 21, fill = "white", size = 2.0, stroke = 0.65, show.legend = FALSE) +
  geom_segment(
    data = first_positive,
    aes(xend = time_ms, y = loss_median_scaled, yend = label_y - 0.05,
        colour = case_label),
    linewidth = 0.30, show.legend = FALSE
  ) +
  geom_text(data = first_positive,
            aes(y = label_y, label = sprintf("%.1f ms", time_ms),
                hjust = label_hjust, colour = case_label),
            vjust = 0.5, size = 2.05, show.legend = FALSE) +
  scale_x_continuous(limits = c(0, profile$x_upper_ms),
                     breaks = seq(0, profile$x_upper_ms, 10),
                     expand = expansion(mult = c(0.005, 0.01))) +
  labs(
    title = "Saved-frame evolution of fixed-domain void loss",
    subtitle = "Open circles mark the first positive saved envelope",
    x = "Physical time (ms)",
    y = expression(paste("Void-fraction loss (", "×", 10^{-4}, ")"))
  ) + theme_paper()

p_b <- ggplot(df, aes(x = fines_k)) + response_layers +
  annotate(
    "text", x = 29.2, y = y_upper * 0.90,
    label = if (is.na(profile$df0p2_net_packed_count_change)) {
      sprintf("df/dp = 0.20\nPost-feed %.3g ms: +%.1f%%",
              postfeed_duration_ms, postfeed_growth_pct)
    } else {
      sprintf("df/dp = 0.20\n%.3g ms: +%s in bed; +%.1f%%",
              postfeed_duration_ms,
              format(profile$df0p2_net_packed_count_change, big.mark = ","),
              postfeed_growth_pct)
    },
    hjust = 1, vjust = 1, size = 2.05, lineheight = 0.95,
    colour = palette[["case2"]], family = "Helvetica"
  ) +
  annotate(
    "segment", x = 29.35, xend = 29.85,
    y = y_upper * 0.82,
    yend = df0p2_postfeed$loss_median_scaled[[nrow(df0p2_postfeed)]],
    linewidth = 0.30, colour = palette[["case2"]],
    arrow = grid::arrow(length = grid::unit(1.2, "mm"), type = "closed")
  ) +
  scale_x_continuous(limits = c(0, 30), breaks = seq(0, 30, 5),
                     expand = expansion(mult = c(0.005, 0.01))) +
  labs(
    title = "Response at matched accumulated loading",
    subtitle = "The same frames indexed by inserted-fine count",
    x = "Inserted fine particles (thousands)",
    y = expression(paste("Void-fraction loss (", "×", 10^{-4}, ")"))
  ) + theme_paper()

if (nrow(df0p1_postfeed) > 0) {
  p_b <- p_b +
    annotate(
      "text", x = 27.0, y = y_upper * 0.70,
      label = sprintf("df/dp = 0.10\n%.3g ms: +%s in bed; +%.1f%%",
                      df0p1_postfeed_duration_ms,
                      format(profile$df0p1_net_packed_count_change, big.mark = ","),
                      df0p1_postfeed_growth_pct),
      hjust = 1, vjust = 1, size = 2.05, lineheight = 0.95,
      colour = palette[["case1"]], family = "Helvetica"
    ) +
    annotate(
      "segment", x = 27.15, xend = 29.80,
      y = y_upper * 0.64,
      yend = df0p1_postfeed$loss_median_scaled[[nrow(df0p1_postfeed)]],
      linewidth = 0.30, colour = palette[["case1"]],
      arrow = grid::arrow(length = grid::unit(1.2, "mm"), type = "closed")
    )
}

p_c <- ggplot(stability, aes(x = time_ms, y = row_label)) +
  geom_hline(yintercept = seq_len(4), colour = "#E2E2E2", linewidth = 0.35) +
  geom_point(aes(colour = state, shape = state), size = 1.55, stroke = 0.5) +
  scale_colour_manual(values = c("Stable" = palette[["stable"]],
                                 "Phase-sensitive" = palette[["sensitive"]])) +
  scale_shape_manual(values = c("Stable" = 16, "Phase-sensitive" = 4)) +
  scale_x_continuous(limits = c(0, profile$x_upper_ms),
                     breaks = seq(0, profile$x_upper_ms, 10),
                     expand = expansion(mult = c(0.005, 0.01))) +
  labs(
    title = "Descriptor robustness to grid origin",
    x = "Physical time (ms)", y = NULL
  ) + theme_paper() +
  theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())

figure <- ((p_a | p_b) / p_c) +
  plot_layout(heights = c(1.65, 1), guides = "collect") +
  plot_annotation(
    tag_levels = "a",
    caption = paste0(
      "Lines show nine-grid-origin medians; bands show minimum--maximum envelopes, not confidence intervals. ",
      "Stability symbols report numerical grid-origin sensitivity.\n",
      profile$caption_status
    ),
    theme = theme(
      plot.caption = element_text(
        family = "Helvetica", size = 5.7, colour = palette[["muted"]],
        hjust = 0, lineheight = 1.05, margin = margin(t = 3)
      )
    )
  ) & theme(legend.position = "bottom")

base <- file.path(out_dir, profile$output_stem)
width_in <- 183 / 25.4
height_in <- 140 / 25.4

svglite::svglite(paste0(base, ".svg"), width = width_in, height = height_in)
print(figure)
dev.off()
grDevices::cairo_pdf(paste0(base, ".pdf"), width = width_in, height = height_in,
                     family = "Helvetica", onefile = TRUE)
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
grDevices::cairo_ps(paste0(base, ".eps"), width = width_in, height = height_in,
                    family = "Helvetica", onefile = FALSE,
                    fallback_resolution = 600)
print(figure)
dev.off()

write.csv(df[, required_columns], paste0(base, "_source_data.csv"),
          row.names = FALSE, quote = TRUE)
qa_lines <- c(
  paste0(
    "status=", profile$name,
    if (mode == "terminal") {
      "_terminal_ct_process_evidence"
    } else {
      "_preterminal_ct_scan_not_terminal_p4_evidence"
    }
  ),
  paste0("manuscript_claims_allowed=", ifelse(mode == "terminal", "true", "false")),
  "backend=R_only", "archetype=quantitative_grid_with_dominant_response_panel",
  "final_size_mm=183x140", paste0("frame_count=", nrow(df)),
  paste0("case_frame_counts=", paste(unname(expected_counts), collapse = ",")),
  "n_definition=saved_DEM_frames", "biological_replicates=not_applicable",
  "technical_replicates=9_fixed_grid_origins_per_saved_frame",
  "grid_origin_count_per_frame=9", "center=nine_phase_median",
  "response_definition=clean_minus_loaded_void_fraction_in_fixed_25um_CT_domain",
  "interval=nine_phase_minimum_to_maximum_not_confidence_interval",
  "inferential_test=none", "multiple_comparison_correction=not_applicable",
  "p_value_display=none", "first_positive_marker=first_saved_frame_not_continuous_onset",
  paste0("df0p2_postfeed_", sprintf("%.0f", postfeed_duration_ms),
         "ms_void_loss_growth_percent=", sprintf("%.6f", postfeed_growth_pct)),
  if (nrow(df0p1_postfeed) > 0) {
    paste0("df0p1_postfeed_", sprintf("%.0f", df0p1_postfeed_duration_ms),
           "ms_void_loss_growth_percent=",
           sprintf("%.6f", df0p1_postfeed_growth_pct))
  } else {
    "df0p1_postfeed_saved_frames=not_yet_available"
  },
  if (!is.na(profile$df0p1_net_packed_count_change)) {
    paste0("df0p1_postfeed_net_packed_count_change=",
           profile$df0p1_net_packed_count_change)
  } else {
    "df0p1_postfeed_net_packed_count_change=not_available_in_fixed_125frame_scan"
  },
  if (!is.na(profile$df0p2_net_packed_count_change)) {
    paste0("df0p2_postfeed_net_packed_count_change=",
           profile$df0p2_net_packed_count_change)
  } else {
    "df0p2_postfeed_net_packed_count_change=not_available_in_fixed_125frame_scan"
  },
  if (!is.na(profile$df0p1_net_packed_count_change)) {
    "postfeed_interpretation=continued_upstream_to_packed_admission_not_compaction_at_fixed_in_bed_inventory"
  } else {
    "postfeed_interpretation=requires_paired_particle_ID_kinematics_not_contained_in_fixed_125frame_figure"
  },
  "raster_image_adjustments=none_pure_quantitative_vector_plot",
  "exports=svg_pdf_eps_tiff600_png300",
  if (!is.na(kinematics_csv)) {
    paste0("paired_kinematics_csv=",
           normalizePath(kinematics_csv, winslash = "/", mustWork = TRUE))
  } else {
    "paired_kinematics_csv=not_supplied"
  },
  paste0("source_csv=", normalizePath(input_csv, winslash = "/", mustWork = TRUE))
)
writeLines(qa_lines, paste0(base, "_qa.txt"))

cat(sprintf("FIGURE_COMPLETE frames=%d cases=%d output=%s\n",
            nrow(df), length(unique(df$case_id)), normalizePath(out_dir)))
