#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(4L, 5L)) {
  stop(paste(
    "Usage: analyze_high_loading_postfeed_particle_kinematics.R",
    "MANIFEST RAW_ROOT TEMPORAL_CSV OUT_DIR [preterminal|terminal]"
  ))
}
manifest_path <- args[[1]]
raw_root <- args[[2]]
temporal_csv <- args[[3]]
out_dir <- args[[4]]
mode <- if (length(args) == 5L) args[[5]] else "preterminal"
if (!mode %in% c("preterminal", "terminal")) {
  stop("mode must be preterminal or terminal")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

bed_length_m <- 0.045
timestep_s <- 4e-9
ct_voxel_size_m <- 25e-6
ct_voxel_shape <- c(1800, 600, 523)
ct_voxel_domain_volume_m3 <- prod(ct_voxel_shape) * ct_voxel_size_m^3
minimum_counts <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 6L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 19L
)
expected_start_steps <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 15000000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 7500000L
)
expected_step_spacing <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 250000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 125000L
)
expected_terminal_steps <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = 25125000L,
  "paper1_clogging_df0p2_ug0p5_n30000" = 12562500L
)
case_labels <- c(
  "paper1_clogging_df0p1_ug0p5_n30000" = "df/dp = 0.10",
  "paper1_clogging_df0p2_ug0p5_n30000" = "df/dp = 0.20"
)

manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)
if (!all(c("case_id", "source_timestep", "remote_relative_path") %in% names(manifest)) ||
    !setequal(unique(manifest$case_id), names(minimum_counts)) ||
    !all(table(manifest$case_id)[names(minimum_counts)] >= minimum_counts)) {
  stop("Expected both complete post-feed case sequences")
}
for (case_id in names(minimum_counts)) {
  steps <- sort(as.integer(manifest$source_timestep[manifest$case_id == case_id]))
  regular_differences <- diff(steps)
  exact_terminal_sequence <-
    length(steps) == 42L &&
      steps[[length(steps)]] == expected_terminal_steps[[case_id]] &&
      all(regular_differences[-length(regular_differences)] ==
            expected_step_spacing[[case_id]]) &&
      regular_differences[[length(regular_differences)]] > 0L &&
      regular_differences[[length(regular_differences)]] <
        expected_step_spacing[[case_id]]
  terminal_sequence_ok <- if (mode == "terminal") {
    exact_terminal_sequence
  } else {
    all(regular_differences == expected_step_spacing[[case_id]]) ||
      exact_terminal_sequence
  }
  if (steps[[1]] != expected_start_steps[[case_id]] ||
      anyDuplicated(steps) || !terminal_sequence_ok) {
    stop("Incomplete, duplicated or nonuniform post-feed sequence for ", case_id)
  }
}

read_dump <- function(path, expected_step) {
  lines <- readLines(path, warn = FALSE)
  step_headers <- which(lines == "ITEM: TIMESTEP")
  atom_headers <- grep("^ITEM: ATOMS ", lines)
  count_headers <- which(lines == "ITEM: NUMBER OF ATOMS")
  if (length(step_headers) != 1L || length(atom_headers) != 1L ||
      length(count_headers) != 1L) {
    stop("Expected one LIGGGHTS frame in ", path)
  }
  step <- as.integer(lines[[step_headers + 1L]])
  n <- as.integer(lines[[count_headers + 1L]])
  columns <- strsplit(sub("^ITEM: ATOMS ", "", lines[[atom_headers]]), " +")[[1]]
  required <- c("id", "type", "x", "y", "z", "radius")
  if (step != expected_step || !all(required %in% columns) || n < 30000L) {
    stop("Unexpected timestep, columns or particle count in ", path)
  }
  first <- atom_headers + 1L
  last <- first + n - 1L
  if (last > length(lines)) stop("Truncated dump: ", path)
  frame <- read.table(
    text = lines[first:last], header = FALSE, col.names = columns,
    stringsAsFactors = FALSE, check.names = FALSE
  )
  frame <- frame[, required]
  frame$id <- as.integer(frame$id)
  frame <- frame[as.integer(frame$type) == 2L, , drop = FALSE]
  if (nrow(frame) != 30000L) {
    stop("Expected exactly 30,000 type-2 particles in ", path)
  }
  if (anyDuplicated(frame$id) || !all(is.finite(as.matrix(frame[c("x", "y", "z")])))) {
    stop("Invalid IDs or coordinates in ", path)
  }
  frame
}

region_of <- function(x) {
  ifelse(x < 0, "upstream", ifelse(x < bed_length_m, "packed", "downstream"))
}

sphere_volume_in_bed_slab <- function(x, radius) {
  lower <- pmax(-radius, -x)
  upper <- pmin(radius, bed_length_m - x)
  primitive <- function(u, r) pi * (r^2 * u - u^3 / 3)
  ifelse(
    upper > lower,
    primitive(upper, radius) - primitive(lower, radius),
    0
  )
}

test_radius <- 1e-4
full_test_volume <- 4 * pi * test_radius^3 / 3
if (!isTRUE(all.equal(
      sphere_volume_in_bed_slab(bed_length_m / 2, test_radius),
      full_test_volume,
      tolerance = 1e-12
    )) ||
    !isTRUE(all.equal(
      sphere_volume_in_bed_slab(0, test_radius),
      full_test_volume / 2,
      tolerance = 1e-12
    )) ||
    sphere_volume_in_bed_slab(-2 * test_radius, test_radius) != 0) {
  stop("Analytic sphere--slab intersection self-check failed")
}

frames <- list()
frame_rows <- list()
for (i in seq_len(nrow(manifest))) {
  row <- manifest[i, ]
  path <- file.path(raw_root, row$remote_relative_path)
  if (!file.exists(path)) stop("Missing dump: ", path)
  frame <- read_dump(path, as.integer(row$source_timestep))
  frame$region <- region_of(frame$x)
  key <- paste(row$case_id, row$source_timestep, sep = "::")
  frames[[key]] <- frame
  counts <- table(factor(frame$region, levels = c("upstream", "packed", "downstream")))
  frame_rows[[key]] <- data.frame(
    case_id = row$case_id,
    case_label = unname(case_labels[[row$case_id]]),
    source_timestep = as.integer(row$source_timestep),
    physical_time_ms = as.integer(row$source_timestep) * timestep_s * 1e3,
    particle_count = nrow(frame),
    upstream_count = unname(counts[["upstream"]]),
    packed_count = unname(counts[["packed"]]),
    downstream_count = unname(counts[["downstream"]]),
    fine_solid_volume_in_ct_slab_m3 =
      sum(sphere_volume_in_bed_slab(frame$x, frame$radius)),
    mean_x_m = mean(frame$x),
    median_x_m = median(frame$x),
    x_q10_m = unname(quantile(frame$x, 0.10, names = FALSE)),
    x_q90_m = unname(quantile(frame$x, 0.90, names = FALSE)),
    stringsAsFactors = FALSE
  )
}
frame_table <- do.call(rbind, frame_rows)
rownames(frame_table) <- NULL
frame_table <- frame_table[order(frame_table$case_id, frame_table$source_timestep), ]

temporal <- read.csv(temporal_csv, stringsAsFactors = FALSE, check.names = FALSE)
temporal <- temporal[
  temporal$source_frame_fine_particle_count == 30000 &
    temporal$case_id %in% names(minimum_counts),
  c("case_id", "source_timestep", "void_fraction_loss_phase_median")
]
frame_table <- merge(
  frame_table, temporal,
  by = c("case_id", "source_timestep"), all.x = TRUE, sort = FALSE
)
if (any(!is.finite(frame_table$void_fraction_loss_phase_median))) {
  stop("Failed to align CT temporal response with particle frames")
}
frame_table <- frame_table[order(frame_table$case_id, frame_table$source_timestep), ]

transition_rows <- list()
case_rows <- list()
for (case_id in names(minimum_counts)) {
  m <- manifest[manifest$case_id == case_id, ]
  m <- m[order(m$source_timestep), ]
  case_transitions <- list()
  for (j in seq_len(nrow(m) - 1L)) {
    a <- frames[[paste(case_id, m$source_timestep[[j]], sep = "::")]]
    b <- frames[[paste(case_id, m$source_timestep[[j + 1L]], sep = "::")]]
    pair <- merge(a, b, by = "id", suffixes = c("_start", "_end"), sort = FALSE)
    if (nrow(pair) != 30000L) stop("Particle IDs do not close for ", case_id)
    dx <- pair$x_end - pair$x_start
    dr <- sqrt(
      (pair$x_end - pair$x_start)^2 +
        (pair$y_end - pair$y_start)^2 +
        (pair$z_end - pair$z_start)^2
    )
    transition <- paste(pair$region_start, pair$region_end, sep = "_to_")
    row <- data.frame(
      case_id = case_id,
      case_label = unname(case_labels[[case_id]]),
      start_step = m$source_timestep[[j]],
      end_step = m$source_timestep[[j + 1L]],
      start_time_ms = m$source_timestep[[j]] * timestep_s * 1e3,
      end_time_ms = m$source_timestep[[j + 1L]] * timestep_s * 1e3,
      matched_particle_count = nrow(pair),
      median_dx_um = median(dx) * 1e6,
      mean_dx_um = mean(dx) * 1e6,
      dx_q10_um = unname(quantile(dx, 0.10, names = FALSE)) * 1e6,
      dx_q90_um = unname(quantile(dx, 0.90, names = FALSE)) * 1e6,
      median_displacement_um = median(dr) * 1e6,
      fraction_moving_downstream = mean(dx > 0),
      fraction_moving_upstream = mean(dx < 0),
      upstream_to_packed_count = sum(transition == "upstream_to_packed"),
      packed_to_downstream_count = sum(transition == "packed_to_downstream"),
      packed_to_upstream_count = sum(transition == "packed_to_upstream"),
      downstream_to_packed_count = sum(transition == "downstream_to_packed"),
      stringsAsFactors = FALSE
    )
    key <- paste(case_id, j, sep = "::")
    transition_rows[[key]] <- row
    case_transitions[[j]] <- row
  }
  a <- frames[[paste(case_id, m$source_timestep[[1]], sep = "::")]]
  b <- frames[[paste(case_id, m$source_timestep[[nrow(m)]], sep = "::")]]
  pair <- merge(a, b, by = "id", suffixes = c("_start", "_end"), sort = FALSE)
  dx <- pair$x_end - pair$x_start
  dr <- sqrt(
    (pair$x_end - pair$x_start)^2 +
      (pair$y_end - pair$y_start)^2 +
      (pair$z_end - pair$z_start)^2
  )
  transition <- paste(pair$region_start, pair$region_end, sep = "_to_")
  ft <- frame_table[frame_table$case_id == case_id, ]
  ft <- ft[order(ft$source_timestep), ]
  case_rows[[case_id]] <- data.frame(
    case_id = case_id,
    case_label = unname(case_labels[[case_id]]),
    duration_ms = ft$physical_time_ms[[nrow(ft)]] - ft$physical_time_ms[[1]],
    particle_count = nrow(pair),
    fine_particle_diameter_m = 2 * median(a$radius),
    upstream_count_start = ft$upstream_count[[1]],
    upstream_count_end = ft$upstream_count[[nrow(ft)]],
    packed_count_start = ft$packed_count[[1]],
    packed_count_end = ft$packed_count[[nrow(ft)]],
    downstream_count_start = ft$downstream_count[[1]],
    downstream_count_end = ft$downstream_count[[nrow(ft)]],
    net_packed_count_change = ft$packed_count[[nrow(ft)]] - ft$packed_count[[1]],
    median_dx_um = median(dx) * 1e6,
    mean_dx_um = mean(dx) * 1e6,
    dx_q10_um = unname(quantile(dx, 0.10, names = FALSE)) * 1e6,
    dx_q90_um = unname(quantile(dx, 0.90, names = FALSE)) * 1e6,
    median_displacement_um = median(dr) * 1e6,
    fraction_moving_downstream = mean(dx > 0),
    fraction_moving_upstream = mean(dx < 0),
    upstream_to_packed_count = sum(transition == "upstream_to_packed"),
    packed_to_downstream_count = sum(transition == "packed_to_downstream"),
    packed_to_upstream_count = sum(transition == "packed_to_upstream"),
    downstream_to_packed_count = sum(transition == "downstream_to_packed"),
    void_loss_change =
      ft$void_fraction_loss_phase_median[[nrow(ft)]] -
        ft$void_fraction_loss_phase_median[[1]],
    exact_fine_solid_volume_in_ct_slab_change_m3 =
      ft$fine_solid_volume_in_ct_slab_m3[[nrow(ft)]] -
        ft$fine_solid_volume_in_ct_slab_m3[[1]],
    spearman_void_loss_vs_packed_count =
      suppressWarnings(cor(
        ft$void_fraction_loss_phase_median, ft$packed_count,
        method = "spearman"
      )),
    stringsAsFactors = FALSE
  )
}

transition_table <- do.call(rbind, transition_rows)
rownames(transition_table) <- NULL
case_table <- do.call(rbind, case_rows)
rownames(case_table) <- NULL
case_table$fine_particle_volume_m3 <-
  pi / 6 * case_table$fine_particle_diameter_m^3
case_table$net_admitted_solid_volume_m3 <-
  case_table$net_packed_count_change * case_table$fine_particle_volume_m3
case_table$net_packed_fraction_of_inserted <-
  case_table$net_packed_count_change / case_table$particle_count
case_table$net_packed_count_rate_per_ms <-
  case_table$net_packed_count_change / case_table$duration_ms
case_table$net_admitted_solid_volume_rate_m3_per_ms <-
  case_table$net_admitted_solid_volume_m3 / case_table$duration_ms
case_table$void_loss_change_rate_per_ms <-
  case_table$void_loss_change / case_table$duration_ms
case_table$expected_void_loss_from_net_admission <-
  case_table$net_admitted_solid_volume_m3 / ct_voxel_domain_volume_m3
case_table$observed_to_expected_void_loss_ratio <-
  case_table$void_loss_change / case_table$expected_void_loss_from_net_admission
case_table$expected_void_loss_from_exact_slab_volume_change <-
  case_table$exact_fine_solid_volume_in_ct_slab_change_m3 /
    ct_voxel_domain_volume_m3
case_table$observed_to_exact_slab_volume_ratio <-
  case_table$void_loss_change /
    case_table$expected_void_loss_from_exact_slab_volume_change

p1 <- case_table[case_table$case_id == names(minimum_counts)[[1]], ]
p2 <- case_table[case_table$case_id == names(minimum_counts)[[2]], ]
pair_comparison <- list(
  fine_particle_volume_ratio_df0p2_over_df0p1 =
    p2$fine_particle_volume_m3 / p1$fine_particle_volume_m3,
  net_packed_count_ratio_df0p2_over_df0p1 =
    p2$net_packed_count_change / p1$net_packed_count_change,
  net_packed_count_rate_ratio_df0p2_over_df0p1 =
    p2$net_packed_count_rate_per_ms / p1$net_packed_count_rate_per_ms,
  net_admitted_solid_volume_ratio_df0p2_over_df0p1 =
    p2$net_admitted_solid_volume_m3 / p1$net_admitted_solid_volume_m3,
  net_admitted_solid_volume_rate_ratio_df0p2_over_df0p1 =
    p2$net_admitted_solid_volume_rate_m3_per_ms /
      p1$net_admitted_solid_volume_rate_m3_per_ms,
  observed_void_loss_change_ratio_df0p2_over_df0p1 =
    p2$void_loss_change / p1$void_loss_change,
  observed_void_loss_change_rate_ratio_df0p2_over_df0p1 =
    p2$void_loss_change_rate_per_ms / p1$void_loss_change_rate_per_ms,
  observed_to_solid_volume_ratio_of_ratios =
    (p2$void_loss_change / p1$void_loss_change) /
      (p2$net_admitted_solid_volume_m3 / p1$net_admitted_solid_volume_m3),
  exact_slab_volume_change_ratio_df0p2_over_df0p1 =
    p2$exact_fine_solid_volume_in_ct_slab_change_m3 /
      p1$exact_fine_solid_volume_in_ct_slab_change_m3,
  observed_to_exact_slab_volume_ratio_of_ratios =
    (p2$void_loss_change / p1$void_loss_change) /
      (p2$exact_fine_solid_volume_in_ct_slab_change_m3 /
         p1$exact_fine_solid_volume_in_ct_slab_change_m3)
)

summary_data <- list(
  schema_version = 1,
  status = if (mode == "terminal") {
    "complete_terminal_postfeed_particle_kinematics"
  } else {
    "complete_preterminal_postfeed_particle_kinematics"
  },
  manuscript_claims_allowed = mode == "terminal",
  analysis_mode = mode,
  scope = paste(
    "Particle-ID paired saved-frame kinematics after 30,000-particle insertion;",
    "positions are discrete observations and do not reconstruct continuous paths or forces."
  ),
  bed_region_definition = list(
    upstream = "x < 0 m",
    packed = "0 <= x < 0.045 m",
    downstream = "x >= 0.045 m"
  ),
  ct_voxel_domain = list(
    voxel_size_m = ct_voxel_size_m,
    voxel_shape = as.list(ct_voxel_shape),
    voxel_domain_volume_m3 = ct_voxel_domain_volume_m3
  ),
  source_frame_count = nrow(frame_table),
  source_particle_rows = sum(frame_table$particle_count),
  all_frames_have_30000_unique_particles = all(frame_table$particle_count == 30000),
  pair_comparison = pair_comparison,
  case_metrics = split(case_table, seq_len(nrow(case_table))),
  manifest = normalizePath(manifest_path, winslash = "/", mustWork = TRUE),
  temporal_csv = normalizePath(temporal_csv, winslash = "/", mustWork = TRUE)
)

write.csv(frame_table, file.path(out_dir, "postfeed_particle_kinematics_frames.csv"),
          row.names = FALSE, quote = TRUE)
write.csv(
  transition_table,
  file.path(out_dir, "postfeed_particle_kinematics_intervals.csv"),
  row.names = FALSE, quote = TRUE
)
write.csv(case_table, file.path(out_dir, "postfeed_particle_kinematics_cases.csv"),
          row.names = FALSE, quote = TRUE)
write_json(
  summary_data,
  file.path(out_dir, "postfeed_particle_kinematics_summary.json"),
  pretty = TRUE, auto_unbox = TRUE, digits = 16, na = "null"
)

p1_change <- as.integer(p1$net_packed_count_change)
p2_change <- as.integer(p2$net_packed_count_change)
p1_error <- 100 * abs(p1$observed_to_exact_slab_volume_ratio - 1)
p2_error <- 100 * abs(p2$observed_to_exact_slab_volume_ratio - 1)
count_rate_ratio <- pair_comparison$net_packed_count_rate_ratio_df0p2_over_df0p1
particle_volume_ratio <- pair_comparison$fine_particle_volume_ratio_df0p2_over_df0p1
solid_rate_ratio <-
  pair_comparison$net_admitted_solid_volume_rate_ratio_df0p2_over_df0p1
direction_sentence <- if (p1_change > 0L && p2_change > 0L) {
  paste(
    "The post-feed rise therefore records continued bed entry rather than",
    "compaction at fixed in-bed inventory."
  )
} else {
  paste(
    "The particle and exact-volume balances, rather than terminal occupancy",
    "alone, define the direction of the post-feed structural response."
  )
}
rate_sentence <- sprintf(
  paste0(
    "The $d_f/d_p=0.20$ net particle-admission rate was %.3f times the ",
    "$d_f/d_p=0.10$ rate, but its per-particle volume was %.3f times larger, ",
    "giving a %.3f-fold admitted-solid-volume rate."
  ),
  count_rate_ratio, particle_volume_ratio, solid_rate_ratio
)

if (mode == "terminal") {
  ratios <- case_table$observed_to_exact_slab_volume_ratio
  if (any(!is.finite(ratios)) || any(abs(ratios - 1) > 0.03)) {
    stop("Terminal sphere--slab volume closure exceeds the frozen 3% tolerance")
  }
  fragment <- c(
    "% Auto-generated from terminal P4 particle-ID and numerical-CT evidence.",
    "At constant total inserted count, the fixed-domain void response was paired",
    "with particle-ID transport after completion of both high-loading trajectories.",
    sprintf(
      paste0("The packed-section inventories changed by %+d and %+d particles for ",
             "$d_f/d_p=0.10$ and 0.20, respectively."),
      p1_change, p2_change
    ),
    sprintf(
      paste0("An analytic sphere--slab calculation that includes particles intersecting ",
             "the CT boundaries reproduced the observed void-loss changes to within ",
             "%.3f\\%% and %.3f\\%%."),
      p1_error, p2_error
    ),
    rate_sentence,
    direction_sentence,
    paste(
      "These are saved-frame balances in the fixed CT domain; they do not prove",
      "adhesion, permanent bridging or continuous particle paths between frames."
    )
  )
  writeLines(
    fragment,
    file.path(out_dir, "high_loading_postfeed_volume_balance_fragment.tex")
  )
} else {
  preliminary_fragment <- c(
    "% PRELIMINARY PROCESS EVIDENCE -- DO NOT PROMOTE BEFORE BOTH P4 ENDPOINTS PASS.",
    "At constant total inserted count, the fixed-domain void loss continued to",
    "increase in both currently observed high-loading trajectories. Particle-ID",
    "pairing attributed this response to continued admission from the upstream buffer:",
    sprintf(
      paste0("the packed-section inventories changed by %+d and %+d particles for ",
             "$d_f/d_p=0.10$ and 0.20, respectively, with no particle centre ",
             "reaching the downstream buffer."),
      p1_change, p2_change
    ),
    sprintf(
      paste0("The analytic sphere--slab balance reproduced the observed void-loss ",
             "increments to within %.3f\\%% and %.3f\\%%."),
      p1_error, p2_error
    ),
    rate_sentence,
    direction_sentence,
    paste(
      "These quantities remain saved-frame process descriptors until both parent",
      "trajectories reach their declared endpoints."
    )
  )
  writeLines(
    preliminary_fragment,
    file.path(
      out_dir,
      "high_loading_postfeed_volume_balance_fragment.PRELIMINARY_NOT_FOR_MANUSCRIPT.tex"
    )
  )
}

cat(sprintf(
  "KINEMATICS_COMPLETE mode=%s cases=%d frames=%d particles=%d output=%s\n",
  mode,
  nrow(case_table), nrow(frame_table), sum(frame_table$particle_count),
  normalizePath(out_dir, winslash = "/", mustWork = TRUE)
))
