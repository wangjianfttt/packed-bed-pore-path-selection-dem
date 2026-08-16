#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7L) {
  stop(paste(
    "Usage: compose_terminal_high_loading_process_fragment.R",
    "KINEMATICS_JSON KINEMATICS_CASES_CSV REARRANGEMENT_JSON",
    "REARRANGEMENT_METRICS_CSV OUT_RESULTS_TEX OUT_CONCLUSION_TEX",
    "OUT_ABSTRACT_TEX"
  ))
}

kinematics_json <- args[[1]]
kinematics_cases_csv <- args[[2]]
rearrangement_json <- args[[3]]
rearrangement_metrics_csv <- args[[4]]
out_tex <- args[[5]]
out_conclusion_tex <- args[[6]]
out_abstract_tex <- args[[7]]

kinematics <- fromJSON(kinematics_json, simplifyVector = FALSE)
rearrangement <- fromJSON(rearrangement_json, simplifyVector = FALSE)
kinematics_cases <- read.csv(kinematics_cases_csv, stringsAsFactors = FALSE)
rearrangement_metrics <- read.csv(
  rearrangement_metrics_csv, stringsAsFactors = FALSE
)

expected_cases <- c(
  "paper1_clogging_df0p1_ug0p5_n30000",
  "paper1_clogging_df0p2_ug0p5_n30000"
)
if (!identical(
      kinematics$status,
      "complete_terminal_postfeed_particle_kinematics"
    ) || !isTRUE(kinematics$manuscript_claims_allowed) ||
    !identical(kinematics$analysis_mode, "terminal") ||
    kinematics$source_frame_count != 84L) {
  stop("Particle-ID result is not the terminal 84-frame result")
}
if (!identical(
      rearrangement$status,
      "complete_terminal_postfeed_domain_occupation_evolution"
    ) || !isTRUE(rearrangement$manuscript_claims_allowed) ||
    !identical(rearrangement$analysis_mode, "terminal") ||
    rearrangement$source_frame_count != 204L) {
  stop("Fixed-domain result is not the terminal 204-frame result")
}
if (!setequal(kinematics_cases$case_id, expected_cases) ||
    nrow(kinematics_cases) != 2L ||
    !setequal(rearrangement_metrics$case_id, expected_cases) ||
    nrow(rearrangement_metrics) != 2L) {
  stop("Expected exactly the two frozen high-loading cases")
}

kinematics_cases <- kinematics_cases[
  match(expected_cases, kinematics_cases$case_id), , drop = FALSE
]
rearrangement_metrics <- rearrangement_metrics[
  match(expected_cases, rearrangement_metrics$case_id), , drop = FALSE
]
if (any(rearrangement_metrics$postfeed_frame_count != 42L) ||
    any(rearrangement_metrics$postfeed_interval_count != 41L) ||
    !all(rearrangement_metrics$all_saved_intervals_nondecreasing)) {
  stop("Terminal fixed-domain sequences are incomplete or not nondecreasing")
}

closure_error_percent <- 100 * abs(
  kinematics_cases$observed_to_exact_slab_volume_ratio - 1
)
if (any(!is.finite(closure_error_percent)) ||
    any(closure_error_percent > 3)) {
  stop("Terminal sphere--slab volume closure exceeds 3%")
}

count_rate_ratio <-
  kinematics_cases$net_packed_count_rate_per_ms[[2]] /
  kinematics_cases$net_packed_count_rate_per_ms[[1]]
particle_volume_ratio <-
  kinematics_cases$fine_particle_volume_m3[[2]] /
  kinematics_cases$fine_particle_volume_m3[[1]]
solid_rate_ratio <-
  kinematics_cases$net_admitted_solid_volume_rate_m3_per_ms[[2]] /
  kinematics_cases$net_admitted_solid_volume_rate_m3_per_ms[[1]]
void_rate_ratio <-
  kinematics_cases$void_loss_change_rate_per_ms[[2]] /
  kinematics_cases$void_loss_change_rate_per_ms[[1]]
envelope_ratios <-
  rearrangement_metrics$net_change_to_maximum_envelope_span_ratio
if (any(kinematics_cases$net_packed_count_change <= 0) ||
    any(kinematics_cases$net_packed_count_rate_per_ms <= 0) ||
    any(kinematics_cases$net_admitted_solid_volume_rate_m3_per_ms <= 0) ||
    any(kinematics_cases$void_loss_change_rate_per_ms <= 0)) {
  stop(paste(
    "Terminal balances do not support the anticipated continued-admission",
    "wording; revise the P4 interpretation before manuscript assembly"
  ))
}
reported <- c(
  count_rate_ratio, particle_volume_ratio, solid_rate_ratio, void_rate_ratio,
  envelope_ratios
)
if (any(!is.finite(reported)) || any(reported <= 0)) {
  stop("Terminal rate or grid-origin comparison is invalid")
}

fragment <- c(
  "% Auto-generated from both terminal P4 R analyses.",
  paste(
    "After completion of both high-loading trajectories, particle-ID transport",
    "and fixed-domain numerical CT gave a closed post-feed balance."
  ),
  sprintf(
    paste0(
      "The packed-section inventories changed by %+.0f and %+.0f particles for ",
      "$d_f/d_p=0.10$ and 0.20, respectively; an analytic sphere--slab ",
      "calculation reproduced the corresponding void-loss changes to within ",
      "%.3f\\%% and %.3f\\%%."
    ),
    kinematics_cases$net_packed_count_change[[1]],
    kinematics_cases$net_packed_count_change[[2]],
    closure_error_percent[[1]], closure_error_percent[[2]]
  ),
  sprintf(
    paste0(
      "Although the $d_f/d_p=0.20$ particle-admission rate was %.3f times the ",
      "$d_f/d_p=0.10$ rate, its %.3f-fold particle volume produced a %.3f-fold ",
      "solid-volume rate, compared with a %.3f-fold void-loss rate."
    ),
    count_rate_ratio, particle_volume_ratio, solid_rate_ratio, void_rate_ratio
  ),
  sprintf(
    paste0(
      "The median fixed-domain void loss was nondecreasing across all 41 saved ",
      "post-feed intervals in each case, and its net change was %.2f and %.2f ",
      "times the respective maximum grid-origin envelope."
    ),
    envelope_ratios[[1]], envelope_ratios[[2]]
  ),
  paste(
    "Together, these saved-frame balances identify continued upstream admission,",
    "rather than compaction at fixed in-bed inventory, as the source of the",
    "post-feed rise; they do not establish adhesion, permanent bridging or",
    "continuous particle paths between frames."
  )
)

dir.create(dirname(out_tex), recursive = TRUE, showWarnings = FALSE)
writeLines(fragment, out_tex)
conclusion_fragment <- c(
  "% Auto-generated from both terminal P4 R analyses.",
  paste(
    "After feed completion, saved-frame particle-ID and exact-volume balances",
    "attributed the continued fixed-domain void-loss rise to further upstream",
    "admission, not compaction at fixed in-bed inventory."
  )
)
dir.create(dirname(out_conclusion_tex), recursive = TRUE, showWarnings = FALSE)
writeLines(conclusion_fragment, out_conclusion_tex)
abstract_fragment <- c(
  "% Auto-generated from both terminal P4 R analyses.",
  "identified continued upstream admission rather than fixed-inventory compaction"
)
dir.create(dirname(out_abstract_tex), recursive = TRUE, showWarnings = FALSE)
writeLines(abstract_fragment, out_abstract_tex)
cat(sprintf(
  "TERMINAL_PROCESS_FRAGMENT_COMPLETE results=%s conclusion=%s abstract=%s\n",
  normalizePath(out_tex, winslash = "/", mustWork = TRUE),
  normalizePath(out_conclusion_tex, winslash = "/", mustWork = TRUE),
  normalizePath(out_abstract_tex, winslash = "/", mustWork = TRUE)
))
