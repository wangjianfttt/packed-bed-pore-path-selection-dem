#!/usr/bin/env Rscript

# Independently recompute the completed M2 pairwise model-form interactions.
# Inputs are frozen CSV/JSON tables plus the 21 matched first-passage tables.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: validate_pairwise_model_form_interactions.R PROJECT_ROOT")
root <- normalizePath(args[[1]], mustWork = TRUE)
pair_dir <- file.path(root, "results", "production", "pairwise_model_form_interactions")
source_dir <- file.path(pair_dir, "source_first_passage")
remote_prefix <- "/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision/"

metrics_path <- file.path(pair_dir, "pairwise_model_form_metrics.csv")
interactions_path <- file.path(pair_dir, "pairwise_model_form_interactions.csv")
robustness_path <- file.path(pair_dir, "pairwise_model_form_condition_robustness.csv")
summary_path <- file.path(pair_dir, "pairwise_model_form_interactions_summary.json")
out_path <- file.path(pair_dir, "pairwise_model_form_interactions_r_validation.json")

read_csv_required <- function(path, required, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  value <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(required, names(value))
  if (length(missing) > 0L) stop(label, " lacks columns: ", paste(missing, collapse = ", "))
  value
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
  list(
    path = substring(resolved, nchar(root) + 2L),
    bytes = unname(file.info(resolved)$size),
    sha256 = sha256_file(resolved)
  )
}

as_bool <- function(x) {
  if (is.logical(x)) return(x)
  tolower(as.character(x)) %in% c("true", "1")
}

near <- function(x, y, tolerance = 1e-12) {
  length(x) == length(y) && all(is.finite(as.numeric(x))) &&
    all(is.finite(as.numeric(y))) &&
    all(abs(as.numeric(x) - as.numeric(y)) <= tolerance)
}

same_text <- function(x, y) identical(as.character(x), as.character(y))

metrics <- read_csv_required(
  metrics_path,
  c("predeclared_role", "model", "run_id", "comparison_horizon_s", "particle_count",
    "crossing_events", "event_fraction", "rmst_s", "rmst_lower_s", "rmst_upper_s",
    "first_passage_path", "first_passage_sha256", "particle_id_sha256"),
  "M2 metric table"
)
reported <- read_csv_required(
  interactions_path,
  c("predeclared_role", "contrast", "baseline_model", "single_a_model", "single_b_model",
    "combined_model", "comparison_horizon_s", "btc_additive_prediction",
    "btc_observed_combined", "btc_interaction", "btc_interaction_particle_count",
    "particle_interaction_positive_contributor_count",
    "particle_interaction_negative_contributor_count",
    "particle_interaction_nonzero_contributor_count", "particle_interaction_positive_score_sum",
    "particle_interaction_negative_score_abs_sum", "particle_interaction_absolute_score_sum",
    "particle_interaction_cancellation_fraction", "net_zero_with_particle_identity_rearrangement",
    "particle_interaction_score_minimum", "particle_interaction_score_maximum",
    "rmst_additive_prediction_s", "rmst_observed_combined_s", "rmst_interaction_point_s",
    "rmst_interaction_lower_s", "rmst_interaction_upper_s",
    "rmst_interaction_point_over_horizon", "rmst_interaction_max_abs_bound_over_horizon",
    "rmst_interaction_interval_contains_zero", "rmst_interaction_direction"),
  "M2 interaction table"
)
robustness <- read_csv_required(
  robustness_path,
  c("contrast", "condition_count", "pooled_btc_interaction_particle_count",
    "pooled_btc_interaction", "positive_condition_count", "negative_condition_count",
    "zero_condition_count", "same_nonzero_btc_sign_all_conditions",
    "btc_sign_reversal_across_conditions", "total_absolute_condition_interaction_particle_count",
    "maximum_absolute_single_condition_particle_count",
    "maximum_single_condition_share_of_total_absolute_count", "maximum_absolute_condition_roles",
    "leave_one_condition_out_pooled_btc_minimum",
    "leave_one_condition_out_pooled_btc_minimum_omitted_role",
    "leave_one_condition_out_pooled_btc_maximum",
    "leave_one_condition_out_pooled_btc_maximum_omitted_role",
    "rmst_positive_resolved_condition_count", "rmst_negative_resolved_condition_count",
    "rmst_unresolved_condition_count", "same_resolved_rmst_direction_all_conditions"),
  "M2 condition-robustness table"
)
summary <- jsonlite::fromJSON(summary_path, simplifyVector = TRUE)

checks <- list(
  m2_has_21_metric_rows = nrow(metrics) == 21L,
  m2_has_seven_models_per_state = length(unique(metrics$model)) == 7L &&
    all(table(metrics$predeclared_role) == 7L),
  m2_has_nine_unique_interactions = nrow(reported) == 9L &&
    !any(duplicated(reported[c("predeclared_role", "contrast")])),
  m2_has_three_robustness_rows = nrow(robustness) == 3L &&
    length(unique(robustness$contrast)) == 3L,
  m2_particle_count_is_3000 = all(metrics$particle_count == 3000L),
  m2_common_horizon_is_0p04_s = all(abs(metrics$comparison_horizon_s - 0.04) <= 1e-12)
)

passage_records <- list()
events <- list()
for (i in seq_len(nrow(metrics))) {
  row <- metrics[i, ]
  remote_path <- as.character(row$first_passage_path)
  if (!startsWith(remote_path, remote_prefix)) stop("Unexpected first-passage path: ", remote_path)
  local_path <- file.path(source_dir, substring(remote_path, nchar(remote_prefix) + 1L))
  actual_sha <- sha256_file(local_path)
  if (!identical(actual_sha, as.character(row$first_passage_sha256))) {
    stop("First-passage SHA mismatch for ", row$run_id)
  }
  passage <- read_csv_required(
    local_path,
    c("particle_id", "first_observed_time_s", "crossed_outlet", "first_crossing_time_s"),
    paste("first-passage table", row$run_id)
  )
  eligible <- passage$first_observed_time_s <= row$comparison_horizon_s + 1e-12
  selected <- passage[eligible, ]
  if (nrow(selected) != row$particle_count || anyDuplicated(selected$particle_id)) {
    stop("Matched particle set is incomplete or duplicated for ", row$run_id)
  }
  crossed <- as_bool(selected$crossed_outlet) & is.finite(selected$first_crossing_time_s) &
    selected$first_crossing_time_s <= row$comparison_horizon_s + 1e-12
  event_count <- sum(crossed)
  if (event_count != row$crossing_events) stop("Crossing count mismatch for ", row$run_id)
  if (abs(event_count / row$particle_count - row$event_fraction) > 1e-12) {
    stop("BTC mismatch for ", row$run_id)
  }
  key <- paste(row$predeclared_role, row$model, sep = "::")
  events[[key]] <- setNames(as.integer(crossed), as.character(selected$particle_id))
  passage_records[[as.character(row$run_id)]] <- source_record(local_path)
}

checks$m2_all_21_first_passage_sha_match <- length(passage_records) == 21L
checks$m2_all_21_raw_event_counts_match_metrics <- length(events) == 21L

recomputed <- reported
for (i in seq_len(nrow(reported))) {
  row <- reported[i, ]
  role <- as.character(row$predeclared_role)
  get_metric <- function(model) {
    found <- metrics[metrics$predeclared_role == role & metrics$model == model, ]
    if (nrow(found) != 1L) stop("Missing metric row for ", role, " / ", model)
    found
  }
  baseline <- get_metric(as.character(row$baseline_model))
  single_a <- get_metric(as.character(row$single_a_model))
  single_b <- get_metric(as.character(row$single_b_model))
  combined <- get_metric(as.character(row$combined_model))
  model_events <- lapply(
    c(baseline$model, single_a$model, single_b$model, combined$model),
    function(model) events[[paste(role, model, sep = "::")]]
  )
  common_ids <- Reduce(intersect, lapply(model_events, names))
  if (length(common_ids) != baseline$particle_count) stop("Particle identities do not align for ", role)
  model_events <- lapply(model_events, function(x) x[sort(common_ids)])
  score <- model_events[[4]] - model_events[[2]] - model_events[[3]] + model_events[[1]]
  count_interaction <- combined$crossing_events - single_a$crossing_events -
    single_b$crossing_events + baseline$crossing_events
  positive_sum <- sum(pmax(score, 0L)); negative_sum <- -sum(pmin(score, 0L))
  absolute_sum <- positive_sum + negative_sum
  rmst_point <- combined$rmst_s - single_a$rmst_s - single_b$rmst_s + baseline$rmst_s
  rmst_lower <- combined$rmst_lower_s - single_a$rmst_upper_s -
    single_b$rmst_upper_s + baseline$rmst_lower_s
  rmst_upper <- combined$rmst_upper_s - single_a$rmst_lower_s -
    single_b$rmst_lower_s + baseline$rmst_upper_s
  direction <- if (rmst_lower > 0) "positive_slower_than_additive" else if (rmst_upper < 0) {
    "negative_faster_than_additive"
  } else "unresolved_at_saved_frame_resolution"
  recomputed$baseline_crossing_events[i] <- baseline$crossing_events
  recomputed$single_a_crossing_events[i] <- single_a$crossing_events
  recomputed$single_b_crossing_events[i] <- single_b$crossing_events
  recomputed$combined_crossing_events[i] <- combined$crossing_events
  recomputed$btc_additive_prediction[i] <- single_a$event_fraction + single_b$event_fraction - baseline$event_fraction
  recomputed$btc_observed_combined[i] <- combined$event_fraction
  recomputed$btc_interaction[i] <- count_interaction / baseline$particle_count
  recomputed$btc_interaction_particle_count[i] <- count_interaction
  recomputed$btc_interaction_within_one_particle_resolution[i] <- abs(count_interaction) <= 1L
  recomputed$particle_interaction_positive_contributor_count[i] <- sum(score > 0L)
  recomputed$particle_interaction_negative_contributor_count[i] <- sum(score < 0L)
  recomputed$particle_interaction_nonzero_contributor_count[i] <- sum(score != 0L)
  recomputed$particle_interaction_positive_score_sum[i] <- positive_sum
  recomputed$particle_interaction_negative_score_abs_sum[i] <- negative_sum
  recomputed$particle_interaction_absolute_score_sum[i] <- absolute_sum
  recomputed$particle_interaction_cancellation_fraction[i] <- if (absolute_sum == 0L) 0 else 1 - abs(count_interaction) / absolute_sum
  recomputed$net_zero_with_particle_identity_rearrangement[i] <- count_interaction == 0L && any(score != 0L)
  recomputed$particle_interaction_score_minimum[i] <- min(score)
  recomputed$particle_interaction_score_maximum[i] <- max(score)
  recomputed$rmst_additive_prediction_s[i] <- single_a$rmst_s + single_b$rmst_s - baseline$rmst_s
  recomputed$rmst_observed_combined_s[i] <- combined$rmst_s
  recomputed$rmst_interaction_point_s[i] <- rmst_point
  recomputed$rmst_interaction_lower_s[i] <- rmst_lower
  recomputed$rmst_interaction_upper_s[i] <- rmst_upper
  recomputed$rmst_interaction_point_over_horizon[i] <- rmst_point / row$comparison_horizon_s
  recomputed$rmst_interaction_max_abs_bound_over_horizon[i] <- max(abs(rmst_lower), abs(rmst_upper)) / row$comparison_horizon_s
  recomputed$rmst_interaction_interval_contains_zero[i] <- rmst_lower <= 0 && rmst_upper >= 0
  recomputed$rmst_interaction_direction[i] <- direction
}

numeric_fields <- c(
  "baseline_crossing_events", "single_a_crossing_events", "single_b_crossing_events",
  "combined_crossing_events", "btc_additive_prediction", "btc_observed_combined",
  "btc_interaction", "btc_interaction_particle_count",
  "particle_interaction_positive_contributor_count", "particle_interaction_negative_contributor_count",
  "particle_interaction_nonzero_contributor_count", "particle_interaction_positive_score_sum",
  "particle_interaction_negative_score_abs_sum", "particle_interaction_absolute_score_sum",
  "particle_interaction_cancellation_fraction", "particle_interaction_score_minimum",
  "particle_interaction_score_maximum", "rmst_additive_prediction_s", "rmst_observed_combined_s",
  "rmst_interaction_point_s", "rmst_interaction_lower_s", "rmst_interaction_upper_s",
  "rmst_interaction_point_over_horizon", "rmst_interaction_max_abs_bound_over_horizon"
)
checks$m2_all_aggregate_interaction_values_recompute <- all(vapply(
  numeric_fields, function(name) near(recomputed[[name]], reported[[name]]), logical(1)
))
checks$m2_all_boolean_interaction_values_recompute <-
  identical(as_bool(recomputed$btc_interaction_within_one_particle_resolution),
            as_bool(reported$btc_interaction_within_one_particle_resolution)) &&
  identical(as_bool(recomputed$net_zero_with_particle_identity_rearrangement),
            as_bool(reported$net_zero_with_particle_identity_rearrangement)) &&
  identical(as_bool(recomputed$rmst_interaction_interval_contains_zero),
            as_bool(reported$rmst_interaction_interval_contains_zero))
checks$m2_all_rmst_directions_recompute <- same_text(
  recomputed$rmst_interaction_direction, reported$rmst_interaction_direction
)
checks$m2_particle_identity_scores_close_to_aggregate_counts <- all(
  recomputed$particle_interaction_positive_score_sum -
    recomputed$particle_interaction_negative_score_abs_sum ==
    recomputed$btc_interaction_particle_count
)

rob_recomputed <- robustness
for (i in seq_len(nrow(robustness))) {
  contrast <- as.character(robustness$contrast[i])
  group <- recomputed[recomputed$contrast == contrast, ]
  counts <- as.integer(group$btc_interaction_particle_count)
  roles <- as.character(group$predeclared_role)
  total_abs <- sum(abs(counts)); max_abs <- max(abs(counts))
  omissions <- lapply(sort(roles), function(omitted) {
    retained <- sum(counts[roles != omitted]) / (sum(roles != omitted) * 3000)
    list(role = omitted, value = retained)
  })
  omission_values <- vapply(omissions, function(x) x$value, numeric(1))
  min_indices <- which(omission_values == min(omission_values))
  max_indices <- which(omission_values == max(omission_values))
  directions <- as.character(group$rmst_interaction_direction)
  positive_rmst <- sum(directions == "positive_slower_than_additive")
  negative_rmst <- sum(directions == "negative_faster_than_additive")
  unresolved_rmst <- sum(directions == "unresolved_at_saved_frame_resolution")
  rob_recomputed$condition_count[i] <- nrow(group)
  rob_recomputed$pooled_btc_interaction_particle_count[i] <- sum(counts)
  rob_recomputed$pooled_btc_interaction[i] <- sum(counts) / (nrow(group) * 3000)
  rob_recomputed$positive_condition_count[i] <- sum(counts > 0)
  rob_recomputed$negative_condition_count[i] <- sum(counts < 0)
  rob_recomputed$zero_condition_count[i] <- sum(counts == 0)
  rob_recomputed$same_nonzero_btc_sign_all_conditions[i] <- all(counts > 0) || all(counts < 0)
  rob_recomputed$btc_sign_reversal_across_conditions[i] <- any(counts > 0) && any(counts < 0)
  rob_recomputed$total_absolute_condition_interaction_particle_count[i] <- total_abs
  rob_recomputed$maximum_absolute_single_condition_particle_count[i] <- max_abs
  rob_recomputed$maximum_single_condition_share_of_total_absolute_count[i] <- if (total_abs == 0) 0 else max_abs / total_abs
  rob_recomputed$maximum_absolute_condition_roles[i] <- paste(sort(roles[abs(counts) == max_abs]), collapse = ";")
  rob_recomputed$leave_one_condition_out_pooled_btc_minimum[i] <- min(omission_values)
  rob_recomputed$leave_one_condition_out_pooled_btc_minimum_omitted_role[i] <- omissions[[min_indices[[1]]]]$role
  rob_recomputed$leave_one_condition_out_pooled_btc_maximum[i] <- max(omission_values)
  rob_recomputed$leave_one_condition_out_pooled_btc_maximum_omitted_role[i] <- omissions[[max_indices[[length(max_indices)]]]]$role
  rob_recomputed$rmst_positive_resolved_condition_count[i] <- positive_rmst
  rob_recomputed$rmst_negative_resolved_condition_count[i] <- negative_rmst
  rob_recomputed$rmst_unresolved_condition_count[i] <- unresolved_rmst
  rob_recomputed$same_resolved_rmst_direction_all_conditions[i] <- positive_rmst == nrow(group) || negative_rmst == nrow(group)
}

rob_numeric <- c(
  "condition_count", "pooled_btc_interaction_particle_count", "pooled_btc_interaction",
  "positive_condition_count", "negative_condition_count", "zero_condition_count",
  "total_absolute_condition_interaction_particle_count",
  "maximum_absolute_single_condition_particle_count",
  "maximum_single_condition_share_of_total_absolute_count",
  "leave_one_condition_out_pooled_btc_minimum", "leave_one_condition_out_pooled_btc_maximum",
  "rmst_positive_resolved_condition_count", "rmst_negative_resolved_condition_count",
  "rmst_unresolved_condition_count"
)
checks$m2_all_condition_robustness_values_recompute <- all(vapply(
  rob_numeric, function(name) near(rob_recomputed[[name]], robustness[[name]]), logical(1)
))
checks$m2_all_condition_robustness_labels_recompute <-
  same_text(rob_recomputed$maximum_absolute_condition_roles, robustness$maximum_absolute_condition_roles) &&
  same_text(rob_recomputed$leave_one_condition_out_pooled_btc_minimum_omitted_role,
            robustness$leave_one_condition_out_pooled_btc_minimum_omitted_role) &&
  same_text(rob_recomputed$leave_one_condition_out_pooled_btc_maximum_omitted_role,
            robustness$leave_one_condition_out_pooled_btc_maximum_omitted_role)
checks$m2_all_condition_robustness_booleans_recompute <-
  identical(as_bool(rob_recomputed$same_nonzero_btc_sign_all_conditions),
            as_bool(robustness$same_nonzero_btc_sign_all_conditions)) &&
  identical(as_bool(rob_recomputed$btc_sign_reversal_across_conditions),
            as_bool(robustness$btc_sign_reversal_across_conditions)) &&
  identical(as_bool(rob_recomputed$same_resolved_rmst_direction_all_conditions),
            as_bool(robustness$same_resolved_rmst_direction_all_conditions))

headline <- list(
  pairwise_contrast_count = nrow(recomputed),
  maximum_absolute_btc_interaction = max(abs(recomputed$btc_interaction)),
  maximum_absolute_btc_interaction_particle_count = max(abs(recomputed$btc_interaction_particle_count)),
  interactions_exceeding_one_particle_btc_resolution = sum(abs(recomputed$btc_interaction_particle_count) > 1),
  maximum_rmst_interaction_bound_over_horizon = max(recomputed$rmst_interaction_max_abs_bound_over_horizon),
  rmst_interactions_with_resolved_direction = sum(!as_bool(recomputed$rmst_interaction_interval_contains_zero)),
  btc_interactions_with_particle_level_cancellation = sum(
    recomputed$particle_interaction_positive_contributor_count > 0 &
      recomputed$particle_interaction_negative_contributor_count > 0
  ),
  net_zero_btc_interactions_with_particle_identity_rearrangement = sum(
    as_bool(recomputed$net_zero_with_particle_identity_rearrangement)
  ),
  maximum_particle_interaction_nonzero_contributor_count = max(recomputed$particle_interaction_nonzero_contributor_count),
  maximum_particle_interaction_cancellation_fraction = max(recomputed$particle_interaction_cancellation_fraction),
  btc_contrasts_same_nonzero_sign_all_conditions = sum(as_bool(rob_recomputed$same_nonzero_btc_sign_all_conditions)),
  btc_contrasts_with_condition_sign_reversal = sum(as_bool(rob_recomputed$btc_sign_reversal_across_conditions)),
  maximum_single_condition_share_of_total_absolute_btc_count = max(rob_recomputed$maximum_single_condition_share_of_total_absolute_count),
  maximum_absolute_leave_one_condition_out_pooled_btc = max(abs(c(
    rob_recomputed$leave_one_condition_out_pooled_btc_minimum,
    rob_recomputed$leave_one_condition_out_pooled_btc_maximum
  ))),
  rmst_contrasts_same_resolved_direction_all_conditions = sum(as_bool(rob_recomputed$same_resolved_rmst_direction_all_conditions))
)
checks$m2_summary_headlines_recompute <- all(vapply(names(headline), function(name) {
  near(headline[[name]], summary[[name]])
}, logical(1)))
checks$m2_summary_scope_stays_descriptive <-
  grepl("not a population-level", summary$scope, fixed = TRUE) &&
  grepl("not estimated", summary$three_factor_scope, fixed = TRUE)

all_checks_passed <- all(unlist(checks, use.names = FALSE))
if (!all_checks_passed) {
  failed <- names(checks)[!unlist(checks, use.names = FALSE)]
  stop("M2 R validation failed: ", paste(failed, collapse = ", "))
}

primary_sources <- lapply(list(
  metrics = metrics_path,
  interactions = interactions_path,
  condition_robustness = robustness_path,
  summary = summary_path
), source_record)

validation <- list(
  schema_version = 1L,
  status = "complete_pairwise_model_form_r_validation",
  backend = "R_only",
  terminal_mode = TRUE,
  mechanism_id = "M2",
  check_count = length(checks),
  checks = checks,
  all_checks_passed = all_checks_passed,
  input_sha256 = c(primary_sources, list(first_passage = passage_records)),
  recomputed = list(
    condition_count = length(unique(recomputed$predeclared_role)),
    model_count_per_condition = length(unique(metrics$model)),
    pairwise_contrast_count = nrow(recomputed),
    headline = headline,
    interactions = lapply(seq_len(nrow(recomputed)), function(i) list(
      predeclared_role = recomputed$predeclared_role[[i]],
      contrast = recomputed$contrast[[i]],
      btc_interaction_particle_count = recomputed$btc_interaction_particle_count[[i]],
      btc_interaction = recomputed$btc_interaction[[i]],
      particle_interaction_nonzero_contributor_count =
        recomputed$particle_interaction_nonzero_contributor_count[[i]],
      particle_interaction_cancellation_fraction =
        recomputed$particle_interaction_cancellation_fraction[[i]],
      rmst_interaction_point_s = recomputed$rmst_interaction_point_s[[i]],
      rmst_interaction_lower_s = recomputed$rmst_interaction_lower_s[[i]],
      rmst_interaction_upper_s = recomputed$rmst_interaction_upper_s[[i]],
      rmst_interaction_direction = recomputed$rmst_interaction_direction[[i]]
    )),
    condition_robustness = lapply(seq_len(nrow(rob_recomputed)), function(i) list(
      contrast = rob_recomputed$contrast[[i]],
      pooled_btc_interaction_particle_count = rob_recomputed$pooled_btc_interaction_particle_count[[i]],
      btc_sign_reversal_across_conditions = as_bool(rob_recomputed$btc_sign_reversal_across_conditions[[i]]),
      maximum_single_condition_share_of_total_absolute_count =
        rob_recomputed$maximum_single_condition_share_of_total_absolute_count[[i]],
      leave_one_condition_out_pooled_btc_minimum =
        rob_recomputed$leave_one_condition_out_pooled_btc_minimum[[i]],
      leave_one_condition_out_pooled_btc_maximum =
        rob_recomputed$leave_one_condition_out_pooled_btc_maximum[[i]]
    ))
  ),
  scope = paste(
    "R independently recomputes the nine completed M2 interactions from 21 frozen metric rows",
    "and 21 SHA-matched first-passage tables, including exact particle-identity cancellation.",
    "The result is descriptive for three fixed operating states and adds no population-level",
    "significance claim or uncomputed three-factor interaction."
  )
)
jsonlite::write_json(validation, out_path, pretty = TRUE, auto_unbox = TRUE, digits = 16)
message("Passed ", length(checks), " independent M2 R checks using 21 SHA-matched first-passage tables.")
