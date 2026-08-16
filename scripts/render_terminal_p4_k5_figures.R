#!/usr/bin/env Rscript

# Render the terminal P4/K5 manuscript figures from completed tabular evidence.
# Numerical analysis remains in the frozen Python workflow; this script is a
# presentation-only R backend and never reads raw DEM dumps.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
  library(svglite)
  library(ragg)
  library(scales)
  library(jsonlite)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "paper1_figure_style.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5L) {
  stop(paste(
    "Usage: render_terminal_p4_k5_figures.R RESULTS_CSV PROFILES_CSV",
    "PATHWAY_CSV GEOMETRIC_OUT_DIR PATHWAY_OUT_DIR [terminal|preflight]",
    "[RESOLUTION_CSV TOPOLOGY_DF0P1_CSV TOPOLOGY_DF0P2_CSV]"
  ))
}
results_csv <- args[[1]]
profiles_csv <- args[[2]]
pathway_csv <- args[[3]]
geometric_out <- args[[4]]
pathway_out <- args[[5]]
mode <- if (length(args) >= 6L) args[[6]] else "terminal"
resolution_csv <- if (length(args) >= 7L) args[[7]] else NA_character_
topology_csvs <- if (length(args) >= 9L) args[8:9] else character()
if (!mode %in% c("terminal", "preflight")) stop("mode must be terminal or preflight")
if (mode == "terminal" && (is.na(resolution_csv) || length(topology_csvs) != 2L)) {
  stop("terminal R render requires the resolution table and two topology tables")
}
dir.create(geometric_out, recursive = TRUE, showWarnings = FALSE)
dir.create(pathway_out, recursive = TRUE, showWarnings = FALSE)

read_required <- function(path, required, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  value <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(required, names(value))
  if (length(missing) > 0L) stop(label, " lacks columns: ", paste(missing, collapse = ", "))
  value
}

results <- read_required(results_csv, c(
  "run_id", "status", "df_over_dp", "debris_total_number", "btc_final",
  "inserted_count_final",
  "max_local_porosity_loss", "connectivity_loss",
  "max_axial_connected_area_loss", "bottleneck_connected_area_loss",
  "insertion_completion_fraction",
  "upstream_centre_fraction_of_inserted", "in_bed_centre_fraction_of_inserted",
  "downstream_buffer_centre_fraction_of_inserted", "removed_outlet_fraction_of_inserted",
  "kozeny_carman_viscous_resistance_increase"
), "geometric results")
profiles <- read_required(profiles_csv, c(
  "run_id", "x_m", "local_porosity_loss"
), "geometric profiles")
pathway <- read_required(pathway_csv, c(
  "timestep", "label", "df_over_dp", "intended_count", "trajectory_status",
  "observed_inventory_to_bed_solid_volume_ratio", "mean_local_porosity_loss",
  "max_local_porosity_loss", "connectivity_loss", "kozeny_carman_resistance_increase"
), "pathway table")

completed <- results[grepl("^complete", as.character(results$status)), , drop = FALSE]
expected_design <- c("0.1:3000", "0.1:30000", "0.2:3000", "0.2:10000", "0.2:30000")
observed_design <- paste(completed$df_over_dp, completed$debris_total_number, sep = ":")
if (mode == "terminal" && !setequal(observed_design, expected_design)) {
  stop("terminal P4/K5 R render requires the declared five-case design")
}
if (mode == "preflight" && nrow(completed) < 4L) {
  stop("preflight R render requires at least four complete cases")
}
if (anyDuplicated(completed$run_id)) stop("duplicate completed run_id")
profiles <- profiles[profiles$run_id %in% completed$run_id, , drop = FALSE]
if (!setequal(unique(profiles$run_id), completed$run_id)) {
  stop("profiles do not cover every rendered completed case")
}
# Compact test/preflight tables may omit x90.  Use the furthest sampled loaded
# profile position only for presentation in that reduced schema; terminal
# production tables carry the directly computed porosity_loss_x90_m value.
if (!"porosity_loss_x90_m" %in% names(completed)) {
  profile_extent <- profiles |>
    group_by(run_id) |>
    summarise(porosity_loss_x90_m = max(x_m[local_porosity_loss > 0], na.rm = TRUE),
              .groups = "drop")
  completed <- left_join(completed, profile_extent, by = "run_id")
}

inventory_columns <- c(
  "upstream_centre_fraction_of_inserted",
  "in_bed_centre_fraction_of_inserted",
  "downstream_buffer_centre_fraction_of_inserted",
  "removed_outlet_fraction_of_inserted"
)
inventory_sums <- rowSums(completed[, inventory_columns, drop = FALSE])
p4_validation_checks <- list(
  exact_five_case_design = setequal(observed_design, expected_design),
  unique_run_ids = !anyDuplicated(completed$run_id),
  profiles_cover_all_cases = setequal(unique(profiles$run_id), completed$run_id),
  result_values_finite = all(is.finite(as.matrix(completed[, c(
    "btc_final", "max_local_porosity_loss", "connectivity_loss",
    "max_axial_connected_area_loss", "bottleneck_connected_area_loss",
    "kozeny_carman_viscous_resistance_increase",
    "inserted_count_final", "insertion_completion_fraction", inventory_columns
  ), drop = FALSE]))),
  inventory_partition_closed = all(abs(inventory_sums - 1) <= 1e-9),
  insertion_completion_minimum_0p95 = all(
    completed$insertion_completion_fraction >= 0.95 &
      completed$insertion_completion_fraction <= 1 &
      completed$inserted_count_final >= 0 &
      completed$inserted_count_final <= completed$debris_total_number &
      abs(
        completed$insertion_completion_fraction -
          completed$inserted_count_final / completed$debris_total_number
      ) <= 1e-12
  )
)
p4_resolution_results <- list()
p4_topology_results <- list()

case_order <- completed |>
  arrange(df_over_dp, debris_total_number) |>
  pull(run_id)
completed <- completed |>
  mutate(
    run_id = factor(run_id, levels = case_order),
    case_label = sprintf("%.2f; %s", df_over_dp,
                         format(debris_total_number, big.mark = ",",
                                scientific = FALSE, trim = TRUE)),
    short_label = sprintf("%.2f\n%s", df_over_dp,
                          format(debris_total_number, big.mark = ",", scientific = FALSE))
  ) |>
  arrange(run_id)
label_levels <- completed$case_label
names(label_levels) <- as.character(completed$run_id)
profiles <- profiles |>
  mutate(
    run_id = factor(run_id, levels = case_order),
    case_label = factor(label_levels[as.character(run_id)], levels = unname(label_levels)),
    x_mm = 1000 * x_m
  )

palette <- paper1_series
names(palette) <- unname(label_levels)
line_types <- c("solid", "dashed", "dotted", "dotdash", "longdash")
names(line_types) <- unname(label_levels)

theme_paper <- paper1_theme()

export_plot <- function(plot, base, width_mm, height_mm) {
  paper1_export(plot, base, width_mm, height_mm)
}

# Fig. 7: terminal CT structure and inventory partition.
p7a <- ggplot(profiles, aes(x_mm, local_porosity_loss, colour = case_label,
                            linetype = case_label, group = case_label)) +
  geom_line(linewidth = 0.90) +
  scale_colour_manual(values = palette) + scale_linetype_manual(values = line_types) +
  labs(x = "Axial position, x (mm)", y = "Local porosity-loss ratio",
       colour = "df/dp; Nf", linetype = "df/dp; Nf") +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE),
         linetype = guide_legend(nrow = 2, byrow = TRUE)) +
  theme_paper + theme(legend.position = "top", legend.text = element_text(size = 7.2))

p7b <- ggplot(completed, aes(max_local_porosity_loss, connectivity_loss,
                             colour = case_label, shape = case_label)) +
  geom_point(size = 2.3, stroke = 0.95, fill = "white") +
  scale_colour_manual(values = palette) + scale_shape_manual(values = c(21, 22, 23, 24, 25)) +
  labs(x = "Maximum local porosity-loss ratio", y = "Inlet-connected void loss") +
  theme_paper + theme(legend.position = "none")

area_long <- bind_rows(
  transmute(completed, run_id, short_label, metric = "Maximum plane-wise",
            value = 100 * max_axial_connected_area_loss),
  transmute(completed, run_id, short_label, metric = "Bottleneck area",
            value = 100 * bottleneck_connected_area_loss)
)
p7c <- ggplot(area_long, aes(factor(run_id, levels = case_order), value,
                             group = run_id)) +
  geom_line(colour = "#B8C2CC", linewidth = 0.74) +
  geom_point(aes(colour = metric, shape = metric), size = 2.2) +
  scale_x_discrete(labels = setNames(completed$short_label, as.character(completed$run_id))) +
  scale_colour_manual(values = c("Maximum plane-wise" = "#E54747",
                                 "Bottleneck area" = "#1479FF")) +
  scale_shape_manual(values = c("Maximum plane-wise" = 16, "Bottleneck area" = 18)) +
  labs(x = "df/dp (top); supplied count, Nf (bottom)",
       y = "Connected-area loss (%)") + theme_paper +
  theme(legend.position = "bottom", legend.text = element_text(size = 7))

inventory_long <- bind_rows(
  transmute(completed, run_id, short_label, location = "Upstream",
            fraction = upstream_centre_fraction_of_inserted),
  transmute(completed, run_id, short_label, location = "Bed",
            fraction = in_bed_centre_fraction_of_inserted),
  transmute(completed, run_id, short_label, location = "Buffer",
            fraction = downstream_buffer_centre_fraction_of_inserted),
  transmute(completed, run_id, short_label, location = "Removed",
            fraction = removed_outlet_fraction_of_inserted)
) |>
  mutate(location = factor(location, levels = c("Upstream", "Bed", "Buffer", "Removed")))
p7d <- ggplot(inventory_long, aes(factor(run_id, levels = case_order), fraction,
                                  fill = location)) +
  geom_col(width = 0.72, colour = "black", linewidth = 0.25) +
  scale_x_discrete(labels = setNames(completed$short_label, as.character(completed$run_id))) +
  scale_fill_manual(values = c(Upstream = "#E7E7E7", Bed = "#1479FF",
                               Buffer = "#111111", Removed = "#E54747")) +
  scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.03))) +
  labs(x = "df/dp (top); supplied count, Nf (bottom)",
       y = "Fraction of inserted particles") + theme_paper +
  theme(legend.position = "bottom", legend.text = element_text(size = 7))

fig7 <- (p7a + p7b) / (p7c + p7d) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(face = "bold", size = 9))
export_plot(fig7, file.path(geometric_out, "geometric_clogging_ct_summary"), 183, 150)

# Fig. 8: multimetric trajectories and localization response space.
p8_data <- completed |>
  mutate(
    size = factor(df_over_dp),
    case = factor(short_label, levels = short_label)
  )
response_long <- bind_rows(
  transmute(p8_data, case, metric = "Resistance increase (%)",
            value = 100 * kozeny_carman_viscous_resistance_increase,
            df_over_dp, debris_total_number),
  transmute(p8_data, case, metric = "Connected-void loss (%)", value = 100 * connectivity_loss,
            df_over_dp, debris_total_number),
  transmute(p8_data, case, metric = "Maximum local loss (%)", value = 100 * max_local_porosity_loss,
            df_over_dp, debris_total_number),
  transmute(p8_data, case, metric = "Porosity-loss x90 (mm)", value = 1000 * porosity_loss_x90_m,
            df_over_dp, debris_total_number)
) |>
  mutate(metric = factor(metric, levels = c("Resistance increase (%)",
                                            "Connected-void loss (%)", "Maximum local loss (%)",
                                            "Porosity-loss x90 (mm)")),
         case = factor(case, levels = rev(levels(case)))) |>
  group_by(metric) |>
  mutate(scaled = value / max(value, na.rm = TRUE),
         size = factor(df_over_dp)) |>
  ungroup()
p8a <- ggplot(response_long, aes(scaled, case, colour = size, shape = size)) +
  geom_segment(aes(x = 0, xend = scaled, yend = case), colour = "#BDBDBD",
               linewidth = 0.62) +
  geom_point(size = 2.25, fill = "white", stroke = 0.90) +
  facet_wrap(~metric, nrow = 1) +
  scale_colour_manual(values = c("0.1" = "#1479FF", "0.2" = "#E54747"),
                      labels = c("df/dp = 0.10", "df/dp = 0.20"), name = NULL) +
  scale_shape_manual(values = c("0.1" = 21, "0.2" = 24),
                     labels = c("df/dp = 0.10", "df/dp = 0.20"), name = NULL) +
  scale_x_continuous(limits = c(0, 1.04), breaks = c(0, 0.5, 1)) +
  labs(x = "Fraction of the largest response in each metric",
       y = expression(paste(d[f]/d[p], " / supplied ", N[f])), tag = "(a)") +
  theme_paper + theme(legend.position = "top", legend.justification = "left",
                      axis.text.x = element_text(size = 6.1), axis.text.y = element_text(size = 6.1),
                      strip.text = element_text(size = 6.5), panel.spacing = unit(2.8, "mm"),
                      plot.tag = element_text(face = "bold", size = 8.5))
p8b <- ggplot(p8_data, aes(1000 * porosity_loss_x90_m, 100 * max_local_porosity_loss,
                           colour = size, shape = size, size = debris_total_number)) +
  geom_point(fill = "white", stroke = 0.92) +
  geom_text(aes(label = paste0(df_over_dp, " / ", scales::label_number(scale = 1e-3,
            suffix = "k")(debris_total_number))), colour = "#111111", size = 2.05,
            fontface = "bold", nudge_x = 0.035, nudge_y = 0.18, show.legend = FALSE) +
  scale_colour_manual(name = NULL, values = c("0.1" = "#1479FF", "0.2" = "#E54747"),
                      labels = c("df/dp = 0.10", "df/dp = 0.20")) +
  scale_shape_manual(name = NULL, values = c("0.1" = 21, "0.2" = 22),
                     labels = c("df/dp = 0.10", "df/dp = 0.20")) +
  scale_size_continuous(name = expression(N[f]), range = c(2.0, 4.8),
                        breaks = c(3000, 10000, 30000),
                        labels = c("3k", "10k", "30k")) +
  guides(colour = "none", shape = "none", size = "none") +
  labs(x = expression(paste("Porosity-loss ", x[90], " (mm)")),
       y = "Maximum local loss (%)", tag = "(b)") +
  theme_paper + theme(legend.position = "none",
                      plot.tag = element_text(face = "bold", size = 8.5))
p8 <- p8a / p8b + plot_layout(heights = c(1.08, 0.88))
export_plot(p8, file.path(geometric_out, "breakthrough_vs_hydraulic_degradation"), 183, 112)

# Fig. 7b: complete loading-to-structure trajectories, with running preflight
# paths shown using open symbols only in preflight mode.
pathway <- pathway |>
  arrange(label, timestep) |>
  mutate(
    display_label = sprintf("df/dp = %.2f; Nf = %s", df_over_dp,
                            format(intended_count, big.mark = ",",
                                   scientific = FALSE, trim = TRUE)),
    display_label = factor(display_label, levels = unique(display_label)),
    point_fill = ifelse(trajectory_status == "running", "white", "colour")
  )
path_levels <- levels(pathway$display_label)
path_palette <- setNames(c(paper1_series, paper1_palette[["muted"]])[seq_along(path_levels)], path_levels)
path_linetypes <- setNames(c("solid", "dashed", "dotdash", "dotted",
                             "longdash", "twodash")[seq_along(path_levels)], path_levels)
path_shapes <- setNames(c(16, 15, 17, 18, 25, 8)[seq_along(path_levels)], path_levels)

path_panel <- function(x, y, xlabel, ylabel) {
  ggplot(pathway, aes(.data[[x]], .data[[y]], colour = display_label,
                      linetype = display_label, shape = display_label,
                      group = display_label)) +
    geom_line(linewidth = 0.88) +
    geom_point(size = 1.75, stroke = 0.85) +
    scale_colour_manual(values = path_palette) +
    scale_linetype_manual(values = path_linetypes) +
    scale_shape_manual(values = path_shapes) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE),
           linetype = guide_legend(nrow = 2, byrow = TRUE),
           shape = guide_legend(nrow = 2, byrow = TRUE)) +
    labs(x = xlabel, y = ylabel) + theme_paper
}
pka <- path_panel("observed_inventory_to_bed_solid_volume_ratio", "mean_local_porosity_loss",
                  "Observed fine-solid inventory / bed solid volume (%)",
                  "Mean porosity loss (%)") +
  scale_x_continuous(labels = label_percent(scale = 100, accuracy = 0.01)) +
  scale_y_continuous(labels = label_percent(scale = 100, accuracy = 0.001))
pkb <- path_panel("mean_local_porosity_loss", "max_local_porosity_loss",
                  "Mean porosity loss (%)", "Maximum local porosity loss (%)") +
  scale_x_continuous(labels = label_percent(scale = 100, accuracy = 0.001)) +
  scale_y_continuous(labels = label_percent(scale = 100, accuracy = 0.1))
pkc <- path_panel("mean_local_porosity_loss", "connectivity_loss",
                  "Mean porosity loss (%)", "Connected-void loss (%)") +
  scale_x_continuous(labels = label_percent(scale = 100, accuracy = 0.001)) +
  scale_y_continuous(labels = label_percent(scale = 100, accuracy = 0.001))
pkd <- path_panel("mean_local_porosity_loss", "kozeny_carman_resistance_increase",
                  "Mean porosity loss (%)",
                  "Axial-porosity-only resistance estimate (%)") +
  scale_x_continuous(labels = label_percent(scale = 100, accuracy = 0.001)) +
  scale_y_continuous(labels = label_percent(scale = 100, accuracy = 0.025))
fig7b <- (pka + pkb) / (pkc + pkd) +
  plot_layout(guides = "collect") + plot_annotation(tag_levels = "a") &
  theme(legend.position = "top", legend.text = element_text(size = 7.2),
        plot.tag = element_text(face = "bold", size = 9))
export_plot(fig7b, file.path(pathway_out, "screening_clogging_pathway"), 183, 140)

# Fig. 7c: 100/50/25 um convergence and terminal topology descriptors.
if (!is.na(resolution_csv)) {
  resolution <- read_required(resolution_csv, c(
    "run_id", "df_over_dp", "debris_total_number", "voxel_size_m",
    "combined_porosity", "connectivity_loss", "max_local_porosity_loss",
    "max_axial_connected_area_loss", "bottleneck_connected_area_loss",
    "kozeny_carman_viscous_resistance_ratio"
  ), "CT resolution table")
  if (length(topology_csvs) != 2L) stop("exactly two topology tables are required")
  topology <- bind_rows(lapply(topology_csvs, function(path) {
    read_required(path, c(
      "case_label", "voxel_size_um", "delta_interface_box_dimension",
      "clean_pore_euler_characteristic", "loaded_pore_euler_characteristic"
    ), "topology table")
  })) |>
    mutate(relative_abs_euler_change_percent = 100 *
             (abs(loaded_pore_euler_characteristic) -
                abs(clean_pore_euler_characteristic)) /
             abs(clean_pore_euler_characteristic))
  resolution <- resolution |>
    mutate(voxel_size_um = 1e6 * voxel_size_m,
           resolution_case = sprintf("df/dp = %.2f; Nf = %s", df_over_dp,
                                     format(debris_total_number, big.mark = ",",
                                            scientific = FALSE, trim = TRUE)))
  expected_sizes <- c(25, 50, 100)
  if (nrow(resolution) != 6L || length(unique(resolution$run_id)) != 2L ||
      !all(vapply(split(resolution$voxel_size_um, resolution$run_id),
                  function(x) setequal(round(x), expected_sizes), logical(1)))) {
    stop("CT resolution table must contain two complete 100/50/25 um triplets")
  }
  if (nrow(topology) != 6L ||
      !setequal(unique(topology$case_label),
                c("b401_df0p1_n30000", "b401_df0p2_n30000")) ||
      !all(vapply(split(topology$voxel_size_um, topology$case_label),
                  function(x) setequal(round(x), expected_sizes), logical(1)))) {
    stop("topology tables must contain the two declared 100/50/25 um triplets")
  }
  resolution_metrics <- c(
    "combined_porosity", "connectivity_loss", "max_local_porosity_loss",
    "max_axial_connected_area_loss", "bottleneck_connected_area_loss",
    "kozeny_carman_viscous_resistance_ratio"
  )
  p4_validation_checks$resolution_two_complete_triplets <- TRUE
  p4_validation_checks$resolution_values_finite <- all(is.finite(
    as.matrix(resolution[, resolution_metrics, drop = FALSE])
  ))
  p4_validation_checks$topology_two_complete_triplets <- TRUE
  p4_validation_checks$topology_values_finite <- all(is.finite(as.matrix(
    topology[, c(
      "delta_interface_box_dimension", "clean_pore_euler_characteristic",
      "loaded_pore_euler_characteristic", "relative_abs_euler_change_percent"
    ), drop = FALSE]
  )))
  p4_validation_checks$clean_euler_nonzero <- all(
    abs(topology$clean_pore_euler_characteristic) > 0
  )
  for (run_id in unique(resolution$run_id)) {
    one <- resolution[resolution$run_id == run_id, , drop = FALSE]
    middle <- one[round(one$voxel_size_um) == 50, , drop = FALSE]
    fine <- one[round(one$voxel_size_um) == 25, , drop = FALSE]
    p4_resolution_results[[as.character(run_id)]] <- lapply(
      resolution_metrics,
      function(metric) abs(as.numeric(middle[[metric]]) - as.numeric(fine[[metric]]))
    )
    names(p4_resolution_results[[as.character(run_id)]]) <- resolution_metrics
  }
  for (case_label in unique(topology$case_label)) {
    one <- topology[topology$case_label == case_label, , drop = FALSE] |>
      arrange(voxel_size_um)
    p4_topology_results[[as.character(case_label)]] <- list(
      voxel_size_um = as.numeric(one$voxel_size_um),
      delta_interface_box_dimension = as.numeric(one$delta_interface_box_dimension),
      relative_abs_euler_change_percent = as.numeric(
        one$relative_abs_euler_change_percent
      )
    )
  }
  resolution$resolution_case <- factor(
    resolution$resolution_case,
    levels = unique(resolution$resolution_case[order(resolution$df_over_dp)])
  )
  resolution_palette <- setNames(c(paper1_palette[["blue"]], paper1_palette[["rose"]]),
                                 levels(resolution$resolution_case))
  resolution_shapes <- setNames(c(16, 22), levels(resolution$resolution_case))
  resolution_linetypes <- setNames(c("solid", "dashed"),
                                   levels(resolution$resolution_case))
  resolution_panel <- function(metric, ylabel, scale = 1, subtract_one = FALSE) {
    plot_data <- resolution |>
      mutate(value = scale * (.data[[metric]] - ifelse(subtract_one, 1, 0)),
             voxel = factor(round(voxel_size_um), levels = c(100, 50, 25)))
    fine <- plot_data[round(plot_data$voxel_size_um) == 25, , drop = FALSE]
    middle <- plot_data[round(plot_data$voxel_size_um) == 50, , drop = FALSE]
    difference <- max(abs(middle$value[match(as.character(fine$run_id),
                                              as.character(middle$run_id))] - fine$value))
    ggplot(plot_data, aes(voxel, value, colour = resolution_case,
                          shape = resolution_case, linetype = resolution_case,
                          group = resolution_case)) +
      annotate("rect", xmin = 2.72, xmax = 3.28, ymin = -Inf, ymax = Inf,
               fill = "#EDF3FA", colour = NA) +
      geom_line(linewidth = 0.88) + geom_point(size = 2.05, stroke = 0.90) +
      scale_colour_manual(values = resolution_palette) +
      scale_shape_manual(values = resolution_shapes) +
      scale_linetype_manual(values = resolution_linetypes) +
      labs(x = "Voxel size (µm)", y = ylabel,
           subtitle = sprintf("max |50-25| = %.3g", difference)) +
      theme_paper +
      theme(plot.subtitle = element_text(size = 6.6, colour = "#111111",
                                         margin = margin(b = 1.5)))
  }
  topology <- topology |>
    mutate(
      resolution_case = factor(
        ifelse(grepl("df0p1", case_label),
               levels(resolution$resolution_case)[1],
               levels(resolution$resolution_case)[2]),
        levels = levels(resolution$resolution_case)
      ),
      voxel = factor(round(voxel_size_um), levels = c(100, 50, 25))
    )
  topology_panel <- function(metric, ylabel, diagnostic = FALSE) {
    panel <- ggplot(topology, aes(voxel, .data[[metric]], colour = resolution_case,
                         shape = resolution_case, linetype = resolution_case,
                         group = resolution_case)) +
      annotate("rect", xmin = 2.72, xmax = 3.28, ymin = -Inf, ymax = Inf,
               fill = "#EDF3FA", colour = NA) +
      geom_hline(yintercept = 0, colour = "#7A8491", linewidth = 0.64,
                 linetype = "dotted") +
      geom_line(linewidth = 0.88) + geom_point(size = 2.05, stroke = 0.90) +
      scale_colour_manual(values = resolution_palette) +
      scale_shape_manual(values = resolution_shapes) +
      scale_linetype_manual(values = resolution_linetypes) +
      labs(x = "Voxel size (µm)", y = ylabel) + theme_paper
    if (diagnostic) {
      values <- topology[[metric]]
      diagnostic_y <- min(c(0, values)) +
        0.12 * (max(c(0, values)) - min(c(0, values)))
      panel <- panel + annotate(
        "text", x = 1.05, y = diagnostic_y, label = "diagnostic",
        hjust = 0, vjust = 0.5, size = 2.25, colour = "#6B7280"
      )
    }
    panel
  }
  resolution_plots <- list(
    resolution_panel("combined_porosity", "Loaded-bed porosity"),
    resolution_panel("connectivity_loss", "Connected-void loss (%)", 100),
    resolution_panel("max_local_porosity_loss", "Maximum local porosity loss (%)", 100),
    resolution_panel("max_axial_connected_area_loss", "Maximum plane-wise area loss (%)", 100),
    resolution_panel("bottleneck_connected_area_loss", "Bottleneck area loss (%)", 100),
    resolution_panel("kozeny_carman_viscous_resistance_ratio",
                     "Axial-porosity-only resistance estimate (%)", 100, TRUE),
    topology_panel("delta_interface_box_dimension", "Apparent increment, ΔD_I", TRUE),
    topology_panel("relative_abs_euler_change_percent",
                   "Euler response, Δ|χ|/|χ0| (%)", TRUE)
  )
  fig7c <- wrap_plots(resolution_plots, ncol = 4, guides = "collect") +
    plot_annotation(tag_levels = "a") &
    theme(legend.position = "top", legend.text = element_text(size = 7.2),
          plot.tag = element_text(face = "bold", size = 8.5))
  export_plot(fig7c, file.path(geometric_out, "ct_resolution_convergence"), 183, 112)
}

p4_all_checks_passed <- length(p4_validation_checks) == 11L &&
  all(unlist(p4_validation_checks, use.names = FALSE))
p4_validation <- list(
  schema_version = 1L,
  status = if (mode == "terminal" && p4_all_checks_passed) {
    "complete_terminal_p4_r_validation"
  } else {
    "preterminal_p4_r_validation"
  },
  backend = "R_only",
  terminal_mode = identical(mode, "terminal"),
  completed_case_count = nrow(completed),
  check_count = length(p4_validation_checks),
  checks = p4_validation_checks,
  all_checks_passed = p4_all_checks_passed,
  maximum_inventory_partition_error = max(abs(inventory_sums - 1)),
  minimum_inventory_partition_sum = min(inventory_sums),
  resolution_50_to_25_absolute_differences = p4_resolution_results,
  topology_resolution_values = p4_topology_results,
  topology_descriptor_interpretation = paste(
    "Interface and Euler panels are secondary numerical diagnostics.",
    "Quantitative interpretation requires both resolution and grid-origin stability;",
    "a plotted value alone is not evidence of a topological phase transition."
  ),
  scope = paste(
    "R independently checks the completed five-case P4 table, particle inventory",
    "partition, 100/50/25 um CT convergence inputs and two topology triplets."
  )
)
jsonlite::write_json(
  p4_validation,
  file.path(geometric_out, "terminal_p4_r_validation.json"),
  auto_unbox = TRUE,
  pretty = TRUE,
  digits = 16
)
if (mode == "terminal" && !p4_all_checks_passed) {
  stop("terminal P4 R validation failed")
}

qa <- c(
  paste0("status=", ifelse(mode == "terminal", "terminal_five_case", "preflight_partial")),
  "backend=R_only",
  paste0("completed_case_count=", nrow(completed)),
  paste0("pathway_trajectory_count=", length(unique(pathway$label))),
  paste0("results_csv=", normalizePath(results_csv, winslash = "/", mustWork = TRUE)),
  paste0("profiles_csv=", normalizePath(profiles_csv, winslash = "/", mustWork = TRUE)),
  paste0("pathway_csv=", normalizePath(pathway_csv, winslash = "/", mustWork = TRUE)),
  paste0("resolution_backend=", ifelse(is.na(resolution_csv), "not_rendered", "R_only")),
  paste0("p4_r_validation_passed=", ifelse(p4_all_checks_passed, "true", "false")),
  paste0("p4_r_validation_check_count=", length(p4_validation_checks)),
  "topology_panels=secondary_diagnostics_require_resolution_and_grid_origin_stability",
  "image_adjustments=none_pure_quantitative_plot",
  "exports=pdf_svg_eps_tiff600_png300"
)
writeLines(qa, file.path(geometric_out, "terminal_p4_k5_r_figure_qa.txt"))
cat(sprintf("R_TERMINAL_FIGURES_COMPLETE mode=%s cases=%d pathways=%d\n",
            mode, nrow(completed), length(unique(pathway$label))))
