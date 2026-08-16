#!/usr/bin/env Rscript

# Render completed validation and benchmark figures from frozen numerical tables.
# This is a presentation-only R backend; it does not run or alter any solver.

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
if (length(args) != 1L) {
  stop("Usage: render_completed_validation_figures.R PROJECT_ROOT")
}
root <- normalizePath(args[[1]], mustWork = TRUE)

required_csv <- function(path, columns, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  value <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(columns, names(value))
  if (length(missing) > 0L) stop(label, " lacks columns: ", paste(missing, collapse = ", "))
  value
}

required_json <- function(path, label) {
  if (!file.exists(path) || file.info(path)$size <= 0) stop(label, " is missing: ", path)
  jsonlite::fromJSON(path, simplifyVector = TRUE)
}

nearly_equal <- function(x, y, tolerance = 1e-12) {
  isTRUE(abs(as.numeric(x) - as.numeric(y)) <= tolerance)
}

theme_paper <- paper1_theme()

export_plot <- function(plot, base, width_mm, height_mm) {
  paper1_export(plot, base, width_mm, height_mm)
}

tagged <- function(plot, tag) {
  plot + labs(tag = tag) + theme(plot.tag = element_text(face = "bold", size = 8),
                                 plot.tag.position = c(0.01, 0.99))
}

# -----------------------------------------------------------------------------
# Component verification: analytical force integration, collision, and voxels.
validation <- file.path(root, "results", "validation")
production <- file.path(root, "results", "production")
stokes <- required_csv(file.path(validation, "single_particle_stokes_velocity.csv"),
                       c("time_s", "vx_dem_m_s", "vx_analytical_m_s"), "Stokes table")
stokes_metrics <- required_json(file.path(validation, "single_particle_stokes_metrics.json"),
                                "Stokes metrics")
orthogonal <- required_csv(file.path(validation, "single_particle_orthogonal_forces.csv"),
                           c("x", "z", "x_analytical_m", "z_analytical_m"),
                           "orthogonal-force table")
orthogonal_metrics <- required_json(file.path(validation, "single_particle_orthogonal_forces_metrics.json"),
                                    "orthogonal-force metrics")
collision_dir <- file.path(validation, "fine_bed_collision_limitforce_calibrated", "dt5p0em10")
collision <- required_csv(file.path(collision_dir, "trajectory.csv"),
                          c("timestep", "vx_left_m_s", "vx_right_m_s"), "collision table")
collision_metrics <- required_json(file.path(collision_dir, "collision_metrics.json"),
                                   "collision metrics")
voxel <- required_csv(file.path(production, "voxel_geometry_validation", "voxel_geometry_validation.csv"),
                      c("geometry", "voxel_size_over_radius", "absolute_relative_volume_error"),
                      "voxel table")
voxel_metrics <- required_json(file.path(production, "voxel_geometry_validation", "voxel_geometry_validation.json"),
                               "voxel metrics")
validation_summary <- required_json(file.path(production, "validation_summary", "validation_results_summary.json"),
                                    "validation summary")

p1a <- ggplot(stokes, aes(1000 * time_s)) +
  geom_line(aes(y = vx_analytical_m_s, colour = "Analytical"), linewidth = 0.90) +
  geom_line(aes(y = vx_dem_m_s, colour = "LIGGGHTS"), linewidth = 0.90, linetype = "dashed") +
  scale_colour_manual(values = c(Analytical = "#1479FF", LIGGGHTS = "#E54747")) +
  labs(x = "Time (ms)", y = expression(paste("Particle velocity, ", v[x], " (m/s)"))) +
  theme_paper + theme(legend.position = c(0.78, 0.18))

x0 <- orthogonal$x[[1]]; z0 <- orthogonal$z[[1]]
orth_long <- bind_rows(
  transmute(orthogonal, dx = 1000 * (x_analytical_m - x0), dz = 1000 * (z0 - z_analytical_m),
            series = "Analytical"),
  transmute(orthogonal, dx = 1000 * (x - x0), dz = 1000 * (z0 - z), series = "LIGGGHTS")
)
p1b <- ggplot(orth_long, aes(dx, dz, colour = series)) +
  geom_line(data = filter(orth_long, series == "Analytical"), linewidth = 0.90) +
  geom_point(data = filter(orth_long, series == "LIGGGHTS") |> slice(seq(1, n(), by = 8)),
             shape = 21, fill = "white", size = 1.25, stroke = 0.78) +
  scale_colour_manual(values = c(Analytical = "#1479FF", LIGGGHTS = "#E54747")) +
  labs(x = expression(paste("Axial displacement, ", Delta*x, " (mm)")),
       y = expression(paste("Downward displacement, ", -Delta*z, " (mm)"))) +
  theme_paper + theme(legend.position = c(0.30, 0.84))

collision$time_us <- collision$timestep * as.numeric(collision_metrics$dt_s) * 1e6
contact_min <- as.numeric(collision_metrics$first_contact_timestep) * as.numeric(collision_metrics$dt_s) * 1e6
contact_max <- as.numeric(collision_metrics$last_contact_timestep) * as.numeric(collision_metrics$dt_s) * 1e6
p1c <- ggplot(collision, aes(time_us)) +
  annotate("rect", xmin = contact_min, xmax = contact_max, ymin = -Inf, ymax = Inf,
           fill = "#F4B6B6") +
  geom_line(aes(y = vx_left_m_s, colour = "Bed particle"), linewidth = 0.90) +
  geom_line(aes(y = vx_right_m_s, colour = "Fine particle"), linewidth = 0.90,
            linetype = "dashed") +
  annotate("text", x = Inf, y = -Inf,
           label = sprintf("atop(e[target] == 0.500, e[DEM] == %.6f)",
                           as.numeric(collision_metrics$measured_restitution)),
           parse = TRUE, hjust = 1.05, vjust = -0.5, size = 2.7) +
  scale_colour_manual(values = c("Bed particle" = "#0057B8", "Fine particle" = "#E54747")) +
  labs(x = expression(paste("Time (", mu, "s)")),
       y = expression(paste("Particle velocity, ", v[x], " (m/s)"))) +
  theme_paper + theme(legend.position = "top", legend.direction = "horizontal")

voxel <- voxel |>
  mutate(geometry_label = recode(geometry,
                                 single_sphere = "Single sphere",
                                 overlapping_equal_spheres = "Overlapping-sphere union"))
p1d <- ggplot(voxel, aes(voxel_size_over_radius, 100 * absolute_relative_volume_error,
                         colour = geometry_label, shape = geometry_label,
                         linetype = geometry_label, group = geometry_label)) +
  geom_line(linewidth = 0.85) + geom_point(fill = "white", size = 1.8, stroke = 0.82) +
  geom_line(data = data.frame(x = c(0.05, 0.20), y = 0.45 * c(0.05, 0.20) / 0.05,
                              geometry_label = "O(h) guide"),
            aes(x, y, colour = geometry_label, linetype = geometry_label), inherit.aes = FALSE,
            show.legend = FALSE) +
  geom_line(data = data.frame(x = c(0.05, 0.20), y = 0.45 * (c(0.05, 0.20) / 0.05)^2,
                              geometry_label = "O(h^2) guide"),
            aes(x, y, colour = geometry_label, linetype = geometry_label), inherit.aes = FALSE,
            show.legend = FALSE) +
  annotate("text", x = 0.062, y = 0.66, label = "O(h)", colour = "#7A7A7A", size = 2.5) +
  annotate("text", x = 0.064, y = 0.43, label = "O(h^2)", colour = "#111111", size = 2.5) +
  scale_x_log10(trans = scales::reverse_trans()) + scale_y_log10() +
  scale_colour_manual(values = c("Single sphere" = "#1479FF", "Overlapping-sphere union" = "#B51F2E",
                                 "O(h) guide" = "#7A7A7A", "O(h^2) guide" = "#111111"),
                      breaks = c("Single sphere", "Overlapping-sphere union")) +
  scale_shape_manual(values = c("Single sphere" = 21, "Overlapping-sphere union" = 22,
                                "O(h) guide" = NA, "O(h^2) guide" = NA),
                     breaks = c("Single sphere", "Overlapping-sphere union")) +
  scale_linetype_manual(values = c("Single sphere" = "solid", "Overlapping-sphere union" = "dashed",
                                   "O(h) guide" = "dotted", "O(h^2) guide" = "dotdash"),
                        breaks = c("Single sphere", "Overlapping-sphere union")) +
  labs(x = expression(paste("Voxel size/radius, ", h/r)), y = "Absolute solid-volume error (%)") +
  guides(colour = guide_legend(override.aes = list(shape = c(21, 22),
                                                    linetype = c("solid", "dashed"))),
         shape = "none", linetype = "none") +
  theme_paper + theme(legend.position = c(0.45, 0.27), legend.text = element_text(size = 7.2))

solver_figure <- (tagged(p1a, "(a)") + tagged(p1b, "(b)")) /
  (tagged(p1c, "(c)") + tagged(p1d, "(d)"))
export_plot(solver_figure,
            file.path(production, "solver_verification", "paper1_solver_verification"), 183, 128)

# -----------------------------------------------------------------------------
# Siahaan et al. single-orifice comparison.
sia_dir <- file.path(production, "siahaan2020_single_orifice")
transit <- required_csv(file.path(sia_dir, "siahaan2020_transit_times.csv"),
                        c("release_position", "density_kg_per_m3", "kt_over_kn", "status",
                          "transit_time_s", "experimental_time_s", "source_dem_time_s"),
                        "Siahaan transit table") |>
  filter(status == "crossed")
positions <- sort(unique(transit$release_position))
reference <- transit |> distinct(release_position, experimental_time_s, source_dem_time_s)
low <- transit |> filter(abs(kt_over_kn - 2/7) < 1e-8) |>
  group_by(release_position) |> summarise(mean = mean(transit_time_s), min = min(transit_time_s),
                                           max = max(transit_time_s), .groups = "drop")
high <- transit |> filter(abs(kt_over_kn - 1) < 1e-8) |>
  group_by(release_position) |> summarise(mean = mean(transit_time_s), min = min(transit_time_s),
                                           max = max(transit_time_s), .groups = "drop")
panel_a <- bind_rows(
  transmute(reference, release_position, value = experimental_time_s, ymin = value, ymax = value,
            series = "Experiment"),
  transmute(reference, release_position, value = source_dem_time_s, ymin = value, ymax = value,
            series = "Source DEM"),
  transmute(low, release_position, value = mean, ymin = min, ymax = max, series = "Present DEM, kt/kn = 2/7"),
  transmute(high, release_position, value = mean, ymin = min, ymax = max, series = "Present DEM, kt/kn = 1")
) |>
  mutate(release_position = factor(release_position, levels = positions),
         series = factor(series, levels = c("Experiment", "Source DEM", "Present DEM, kt/kn = 2/7",
                                            "Present DEM, kt/kn = 1")))
p2a <- ggplot(panel_a, aes(release_position, value, colour = series, shape = series, group = series)) +
  geom_line(position = position_dodge(width = 0.55), linewidth = 0.72) +
  geom_errorbar(aes(ymin = ymin, ymax = ymax), position = position_dodge(width = 0.55),
                width = 0.12, linewidth = 0.64) +
  geom_point(position = position_dodge(width = 0.55), size = 1.9, stroke = 0.85) +
  scale_colour_manual(values = c("#1479FF", "#4A4A4A", "#0057B8", "#E54747")) +
  scale_shape_manual(values = c(16, 22, 17, 23)) +
  coord_cartesian(ylim = c(0.18, 0.54)) +
  labs(x = "Release position", y = "Transit time (s)") + theme_paper +
  theme(legend.position = "top", legend.text = element_text(size = 7.1)) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE))

reference_key <- select(reference, release_position, experimental_time_s)
error_summary <- bind_rows(
  transmute(reference, release_position, model = "Source DEM",
            mean = 100 * (source_dem_time_s - experimental_time_s) / experimental_time_s,
            min = mean, max = mean),
  left_join(low, reference_key, by = "release_position") |>
    transmute(release_position, model = "Present DEM: kt/kn = 2/7",
              mean = 100 * (mean - experimental_time_s) / experimental_time_s,
              min = 100 * (min - experimental_time_s) / experimental_time_s,
              max = 100 * (max - experimental_time_s) / experimental_time_s),
  left_join(high, reference_key, by = "release_position") |>
    transmute(release_position, model = "Present DEM: kt/kn = 1",
              mean = 100 * (mean - experimental_time_s) / experimental_time_s,
              min = 100 * (min - experimental_time_s) / experimental_time_s,
              max = 100 * (max - experimental_time_s) / experimental_time_s)
) |>
  mutate(release_position = factor(release_position, levels = positions),
         model = factor(model, levels = c("Source DEM", "Present DEM: kt/kn = 2/7",
                                          "Present DEM: kt/kn = 1")))
p2b <- ggplot(error_summary, aes(release_position, mean, group = model, colour = model)) +
  geom_hline(yintercept = 0, colour = "#111111", linetype = "dashed", linewidth = 0.55) +
  geom_ribbon(aes(ymin = min, ymax = max, fill = model), alpha = 0.18,
              colour = NA, show.legend = FALSE) +
  geom_line(linewidth = 0.82) +
  geom_point(size = 1.85, fill = "white", shape = 21, stroke = 0.80) +
  facet_wrap(~model, ncol = 1) +
  scale_colour_manual(values = c("Source DEM" = "#111111",
                                 "Present DEM: kt/kn = 2/7" = "#1479FF",
                                 "Present DEM: kt/kn = 1" = "#E54747")) +
  scale_fill_manual(values = c("Source DEM" = "#111111",
                               "Present DEM: kt/kn = 2/7" = "#1479FF",
                               "Present DEM: kt/kn = 1" = "#E54747")) +
  labs(x = "Release position", y = "Relative transit-time error (%)") +
  theme_paper + theme(legend.position = "none", strip.text = element_text(size = 6.6),
                      panel.spacing = unit(1.5, "mm"))

sia_figure <- tagged(p2a, "(a)") + tagged(p2b, "(b)") + plot_layout(widths = c(1.12, 0.88))
export_plot(sia_figure, file.path(sia_dir, "siahaan2020_single_orifice_validation"), 183, 92)

# -----------------------------------------------------------------------------
# Delaunay geometric pore accessibility.
del_dir <- file.path(production, "delaunay_stage2")
throats <- required_csv(file.path(del_dir, "delaunay_bulk_throat_distribution.csv"),
                        c("throat_diameter_over_dp"), "Delaunay throat table")
access <- required_csv(file.path(del_dir, "delaunay_size_accessibility.csv"),
                       c("df_over_dp", "bulk_face_passable_fraction",
                         "inlet_accessible_bulk_volume_fraction"), "Delaunay accessibility table")
del_metrics <- required_json(file.path(del_dir, "delaunay_pore_throat_metrics.json"), "Delaunay metrics")
if (is.null(del_metrics$bed_data_path) || length(del_metrics$bed_data_path) == 0L) {
  bed_path <- file.path(
    root, "results", "partial", "inlet_ct_resolution_inputs",
    "paper1_bed_b401_reequilibrated_stage2_90gpa.data"
  )
} else {
  bed_path <- as.character(del_metrics$bed_data_path)
}
if (!file.exists(bed_path)) stop("Accepted bed file is missing: ", bed_path)
bed_lines <- readLines(bed_path, warn = FALSE)
atoms_index <- which(trimws(bed_lines) == "Atoms")[[1]]
candidate <- bed_lines[(atoms_index + 1L):length(bed_lines)]
candidate <- candidate[grepl("^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]", candidate)]
fields <- strsplit(trimws(candidate), "[[:space:]]+")
fields <- fields[lengths(fields) >= 7L]
bed <- do.call(rbind, lapply(fields, function(x) c(type = as.numeric(x[[2]]),
                                                   x = as.numeric(x[[5]]), y = as.numeric(x[[6]]),
                                                   z = as.numeric(x[[7]])))) |> as.data.frame()
bed <- bed[bed$type == 1, , drop = FALSE]
mid_y <- 0.5 * (min(bed$y) + max(bed$y)); radius <- 0.5e-3
section <- bed[abs(bed$y - mid_y) < radius, , drop = FALSE]
section$r <- sqrt(radius^2 - (section$y - mid_y)^2)
theta <- seq(0, 2*pi, length.out = 37)
circles <- bind_rows(lapply(seq_len(nrow(section)), function(i) {
  data.frame(id = i, x_mm = 1000 * (section$x[[i]] + section$r[[i]] * cos(theta)),
             z_mm = 1000 * (section$z[[i]] + section$r[[i]] * sin(theta)))
}))
p3a <- ggplot(circles, aes(x_mm, z_mm, group = id)) +
  geom_polygon(fill = "#E7E7E7", colour = "#4A4A4A", linewidth = 0.12) +
  coord_fixed(xlim = c(0, 45), ylim = c(0, max(13, 1000 * (max(bed$z) + radius))), expand = FALSE) +
  labs(x = expression(paste("Axial position, ", x, " (mm)")),
       y = expression(paste("Vertical position, ", z, " (mm)"))) + theme_paper

sorted_d <- sort(throats$throat_diameter_over_dp)
cdf <- data.frame(d = sorted_d, fraction = seq_along(sorted_d) / length(sorted_d))
p3b <- ggplot(cdf, aes(d, fraction)) +
  annotate("rect", xmin = 0.0175, xmax = 0.03, ymin = -Inf, ymax = Inf, fill = "#E7E7E7") +
  geom_line(colour = "#1479FF", linewidth = 0.90) +
  coord_cartesian(xlim = c(0, min(0.35, quantile(sorted_d, 0.995))), ylim = c(0, 1)) +
  labs(x = expression(paste("Geometric throat diameter, ", d[t]/d[p])), y = "Cumulative fraction") +
  theme_paper
access_long <- bind_rows(
  transmute(access, ratio = df_over_dp, value = bulk_face_passable_fraction,
            metric = "Passable-face fraction"),
  transmute(access, ratio = df_over_dp, value = inlet_accessible_bulk_volume_fraction,
            metric = "Accessible-volume fraction")
)
p3c <- ggplot(access_long, aes(ratio, value, colour = metric, shape = metric, linetype = metric)) +
  annotate("rect", xmin = 0.0175, xmax = 0.03, ymin = -Inf, ymax = Inf, fill = "#E7E7E7") +
  geom_line(linewidth = 0.90) + geom_point(size = 1.9, fill = "white", stroke = 0.82) +
  scale_colour_manual(values = c("Passable-face fraction" = "#1479FF",
                                 "Accessible-volume fraction" = "#E54747")) +
  scale_shape_manual(values = c(16, 22)) + scale_linetype_manual(values = c("solid", "dashed")) +
  coord_cartesian(ylim = c(0, 1.05)) +
  labs(x = expression(paste("Fine-particle size ratio, ", d[f]/d[p])),
       y = "Geometric accessibility") + theme_paper +
  theme(legend.position = c(0.48, 0.18), legend.text = element_text(size = 7.1))

del_figure <- tagged(p3a, "(a)") / (tagged(p3b, "(b)") + tagged(p3c, "(c)")) +
  plot_layout(heights = c(0.86, 1.25))
export_plot(del_figure, file.path(del_dir, "delaunay_pore_throat_accessibility"), 179, 116)

# -----------------------------------------------------------------------------
# Corrected Kikuchi benchmark with explicit bounded disagreement.
kik_dir <- file.path(production, "published_benchmark")
profiles <- required_csv(file.path(kik_dir, "radial_collection_profiles.csv"),
                         c("run_id", "radius_mm", "collection_ratio", "annular_area_m2"),
                         "Kikuchi profile table")
events <- required_csv(file.path(kik_dir, "published_dispersion_first_passage_events.csv"),
                       c("run_id", "elapsed_after_final_insertion_s",
                         "cumulative_crossing_fraction_of_inserted"), "Kikuchi event table")
metrics <- required_csv(file.path(kik_dir, "published_dispersion_validation_metrics.csv"),
                        c("run_id", "crossing_fraction", "rmse_normalized_by_experimental_range",
                          "correlation"), "Kikuchi metrics")
stability <- required_json(file.path(kik_dir, "kikuchi_profile_stability.json"), "Kikuchi stability")
experiment <- required_csv(file.path(root, "results", "published_benchmark", "kikuchi2015_digitized_profile.csv"),
                           c("radius_mm", "experimental_collection_ratio",
                             "digitization_tolerance_collection_ratio"), "Kikuchi experiment")
published <- required_csv(file.path(root, "results", "published_benchmark",
                                    "kikuchi2015_digitized_calculation_profile.csv"),
                          c("radius_mm", "published_calculation_collection_ratio"), "Kikuchi published DEM")
if (length(unique(profiles$run_id)) != 1L || length(unique(events$run_id)) != 1L ||
    length(unique(metrics$run_id)) != 1L || unique(profiles$run_id) != unique(events$run_id) ||
    unique(profiles$run_id) != unique(metrics$run_id) || stability$run_id != unique(profiles$run_id)) {
  stop("Kikuchi tables do not identify one common selected run")
}
if (!isTRUE(stability$profile_stability_passed) || !identical(stability$experiment_shape_agreement_passed, FALSE)) {
  stop("Kikuchi bounded-disagreement conditions are not met")
}
exp_df <- transmute(experiment, radius_mm, value = experimental_collection_ratio,
                    tolerance = digitization_tolerance_collection_ratio, series = "Experiment")
pub_df <- transmute(published, radius_mm, value = published_calculation_collection_ratio,
                    tolerance = 0, series = "Published DEM")
cur_df <- transmute(profiles, radius_mm, value = collection_ratio, tolerance = 0, series = "Present DEM")
profile_long <- bind_rows(exp_df, pub_df, cur_df) |>
  mutate(series = factor(series, levels = c("Experiment", "Published DEM", "Present DEM")))
cols <- c("Experiment" = "#1479FF", "Published DEM" = "#7A7A7A", "Present DEM" = "#0057B8")
p4a <- ggplot(profile_long, aes(radius_mm, value, colour = series, shape = series, linetype = series)) +
  geom_errorbar(data = filter(profile_long, series == "Experiment"),
                aes(ymin = value - tolerance, ymax = value + tolerance), width = 0.8, linewidth = 0.4) +
  geom_line(linewidth = 0.90) + geom_point(size = 1.8, stroke = 0.82) +
  geom_hline(yintercept = 1, colour = "#111111", linetype = "dotted") +
  annotate("text", x = Inf, y = -Inf,
           label = sprintf("NRMSE = %.3f\nr = %.3f", metrics$rmse_normalized_by_experimental_range[[1]],
                           metrics$correlation[[1]]), hjust = 1.05, vjust = -0.5,
           colour = "#E54747", size = 2.7) +
  scale_colour_manual(values = cols) + scale_shape_manual(values = c(18, 22, 16)) +
  scale_linetype_manual(values = c("solid", "dashed", "dotdash")) +
  labs(x = "Collection radius (mm)", y = "Area-normalized collection ratio") +
  theme_paper + theme(legend.position = "top", legend.text = element_text(size = 7.1))

annular_area <- function(radius_mm) {
  radius <- radius_mm / 1000
  edges <- numeric(length(radius) + 1L)
  edges[2:length(radius)] <- 0.5 * (radius[-length(radius)] + radius[-1])
  edges[[1]] <- max(0, radius[[1]] - 0.5 * (radius[[2]] - radius[[1]]))
  edges[[length(edges)]] <- tail(radius, 1) + 0.5 * (tail(radius, 1) - radius[[length(radius) - 1]])
  pi * diff(edges^2)
}
cdf_frame <- function(radius, value, area, series) {
  order_index <- order(radius); radius <- radius[order_index]; weights <- value[order_index] * area[order_index]
  data.frame(radius_mm = radius, cdf = cumsum(weights) / sum(weights), series = series)
}
cdf_long <- bind_rows(
  cdf_frame(experiment$radius_mm, experiment$experimental_collection_ratio,
            annular_area(experiment$radius_mm), "Experiment"),
  cdf_frame(published$radius_mm, published$published_calculation_collection_ratio,
            annular_area(published$radius_mm), "Published DEM"),
  cdf_frame(profiles$radius_mm, profiles$collection_ratio, profiles$annular_area_m2, "Present DEM")
)
p4b <- ggplot(cdf_long, aes(radius_mm, cdf, colour = series, shape = series, linetype = series)) +
  geom_line(linewidth = 0.90) + geom_point(size = 1.8, stroke = 0.82) +
  scale_colour_manual(values = cols) + scale_shape_manual(values = c(18, 22, 16)) +
  scale_linetype_manual(values = c("solid", "dashed", "dotdash")) +
  coord_cartesian(ylim = c(0, 1.03)) +
  labs(x = "Collection radius (mm)", y = "Radial cumulative fraction") +
  theme_paper + theme(legend.position = c(0.72, 0.26))

drift <- stability$profile_drift; bounds <- stability$stability_bounds
ratio_df <- data.frame(
  label = factor(c("TV", "W[1]", "abs(Delta*bar(r))", "abs(Delta*f['>50'])"),
                 levels = c("TV", "W[1]", "abs(Delta*bar(r))", "abs(Delta*f['>50'])")),
  value = c(drift$total_variation_distance / bounds$total_variation_distance,
            drift$wasserstein_distance_mm / bounds$wasserstein_distance_mm,
            abs(drift$mean_radius_change_mm) / bounds$absolute_mean_radius_change_mm,
            abs(drift$outside_50mm_fraction_change) / bounds$absolute_outside_50mm_fraction_change)
)
p4c <- ggplot(ratio_df, aes(label, value, fill = label)) +
  geom_col(width = 0.62, colour = "black", linewidth = 0.3) +
  geom_hline(yintercept = 1, colour = "#E54747", linetype = "dashed") +
  geom_text(aes(label = sprintf("%.2f", value)), vjust = -0.35, size = 2.7) +
  scale_fill_manual(values = c("#1479FF", "#0057B8", "#111111", "#E54747")) +
  scale_y_continuous(limits = c(0, max(1.12, max(ratio_df$value) * 1.18)), expand = expansion(mult = c(0, 0))) +
  scale_x_discrete(labels = scales::parse_format()) +
  labs(x = NULL, y = "Observed drift / stability limit") + theme_paper + theme(legend.position = "none")

events <- arrange(events, elapsed_after_final_insertion_s)
step_df <- bind_rows(data.frame(elapsed_after_final_insertion_s = min(0, events$elapsed_after_final_insertion_s[[1]]),
                                cumulative_crossing_fraction_of_inserted = 0), events)
marker_index <- unique(round(seq(1, nrow(step_df), length.out = 10)))
final_fraction <- metrics$crossing_fraction[[1]]
p4d <- ggplot(step_df, aes(elapsed_after_final_insertion_s,
                           cumulative_crossing_fraction_of_inserted)) +
  geom_step(direction = "hv", colour = "#0057B8", linewidth = 0.90) +
  geom_point(data = step_df[marker_index, ], colour = "#0057B8", size = 1.5) +
  geom_hline(yintercept = final_fraction, colour = "#7A7A7A", linetype = "dotted") +
  annotate("text", x = Inf, y = 0, label = sprintf("Finite-window value = %.3f", final_fraction),
           hjust = 1.05, vjust = -0.5, size = 2.7) +
  coord_cartesian(ylim = c(0, max(0.52, final_fraction * 1.10))) +
  labs(x = "Time after feed completion (s)", y = "Cumulative first-passage fraction") + theme_paper

kik_figure <- (tagged(p4a, "(a)") + tagged(p4b, "(b)")) /
  (tagged(p4c, "(c)") + tagged(p4d, "(d)"))
export_plot(kik_figure, file.path(kik_dir, "published_dispersion_validation"), 183, 133)

# -----------------------------------------------------------------------------
# Independent R recomputation of the headline component and benchmark metrics.
stokes_rmse <- sqrt(mean((stokes$vx_dem_m_s - stokes$vx_analytical_m_s)^2))
stokes_normalized_rmse <- stokes_rmse / 2.0
orthogonal_max_velocity_error <- max(
  abs(orthogonal$vx - orthogonal$vx_analytical_m_s),
  abs(orthogonal$vz - orthogonal$vz_analytical_m_s)
)
orthogonal_max_position_error <- max(
  abs(orthogonal$x - orthogonal$x_analytical_m),
  abs(orthogonal$z - orthogonal$z_analytical_m)
)
collision_restitution <- as.numeric(collision_metrics$rebound_relative_speed_m_s) /
  as.numeric(collision_metrics$approach_relative_speed_m_s)
voxel_error_50 <- max(voxel$absolute_relative_volume_error[
  abs(voxel$voxel_size_over_radius - 0.1) < 1e-12
])
voxel_error_25 <- max(voxel$absolute_relative_volume_error[
  abs(voxel$voxel_size_over_radius - 0.05) < 1e-12
])

sia_reference <- transit |>
  filter(abs(density_kg_per_m3 - 2500) < 1e-12, abs(kt_over_kn - 2/7) < 1e-8) |>
  arrange(release_position)
sia_errors <- sia_reference$transit_time_s - sia_reference$experimental_time_s
sia_recomputed <- list(
  case_count = nrow(sia_reference),
  predicted_mean_s = mean(sia_reference$transit_time_s),
  observed_mean_s = mean(sia_reference$experimental_time_s),
  mae_s = mean(abs(sia_errors)),
  rmse_s = sqrt(mean(sia_errors^2)),
  bias_s = mean(sia_errors),
  pearson_r = cor(sia_reference$transit_time_s, sia_reference$experimental_time_s),
  mean_relative_error_percent = 100 * mean(sia_errors) / mean(sia_reference$experimental_time_s)
)

kik_joined <- merge(
  profiles[, c("radius_mm", "collection_ratio")],
  experiment[, c("radius_mm", "experimental_collection_ratio")],
  by = "radius_mm", sort = TRUE
)
kik_errors <- kik_joined$collection_ratio - kik_joined$experimental_collection_ratio
kik_recomputed <- list(
  radial_point_count = nrow(kik_joined),
  rmse = sqrt(mean(kik_errors^2)),
  range_normalized_rmse = sqrt(mean(kik_errors^2)) /
    diff(range(kik_joined$experimental_collection_ratio)),
  correlation = cor(kik_joined$collection_ratio, kik_joined$experimental_collection_ratio),
  amplitude_criterion_met = sqrt(mean(kik_errors^2)) /
    diff(range(kik_joined$experimental_collection_ratio)) <= 0.20
)

sia_claim <- validation_summary$headline_metrics$single_orifice
kik_claim <- validation_summary$headline_metrics$packed_bed_dispersion
benchmark_checks <- list(
  stokes_sample_count_matches = nrow(stokes) == as.integer(stokes_metrics$sample_count),
  stokes_rmse_matches = nearly_equal(stokes_rmse, stokes_metrics$rmse_m_s),
  stokes_normalized_rmse_matches = nearly_equal(stokes_normalized_rmse, stokes_metrics$normalized_rmse),
  orthogonal_sample_count_matches = nrow(orthogonal) == as.integer(orthogonal_metrics$sample_count),
  orthogonal_raw_errors_finite = is.finite(orthogonal_max_velocity_error) && is.finite(orthogonal_max_position_error),
  orthogonal_reported_check_passed = isTRUE(orthogonal_metrics$passed),
  collision_restitution_matches = nearly_equal(collision_restitution, collision_metrics$measured_restitution),
  collision_restitution_within_0p01_percent = abs(collision_restitution - 0.5) / 0.5 < 1e-4,
  voxel_50um_error_matches = nearly_equal(voxel_error_50, voxel_metrics$maximum_absolute_relative_error_at_50um),
  voxel_25um_error_matches = nearly_equal(voxel_error_25, voxel_metrics$maximum_absolute_relative_error_at_25um),
  voxel_50um_limit_passed = voxel_error_50 <= 0.01,
  voxel_25um_limit_passed = voxel_error_25 <= 0.002,
  siahaan_exact_six_positions = sia_recomputed$case_count == 6L && !anyDuplicated(sia_reference$release_position),
  siahaan_predicted_mean_matches = nearly_equal(sia_recomputed$predicted_mean_s, sia_claim$predicted_mean_s),
  siahaan_observed_mean_matches = nearly_equal(sia_recomputed$observed_mean_s, sia_claim$observed_mean_s),
  siahaan_rmse_matches = nearly_equal(sia_recomputed$rmse_s, sia_claim$rmse_s),
  siahaan_position_correlation_matches = nearly_equal(sia_recomputed$pearson_r, sia_claim$position_pearson_r),
  siahaan_mean_scale_error_bounded = abs(sia_recomputed$mean_relative_error_percent) < 10,
  kikuchi_exact_nine_radial_points = kik_recomputed$radial_point_count == 9L,
  kikuchi_rmse_matches_table = nearly_equal(kik_recomputed$rmse, metrics$rmse[[1]]),
  kikuchi_nrmse_matches_table = nearly_equal(kik_recomputed$range_normalized_rmse, metrics$rmse_normalized_by_experimental_range[[1]]),
  kikuchi_correlation_matches_table = nearly_equal(kik_recomputed$correlation, metrics$correlation[[1]]),
  kikuchi_nrmse_matches_summary = nearly_equal(kik_recomputed$range_normalized_rmse, kik_claim$range_normalized_rmse),
  kikuchi_correlation_matches_summary = nearly_equal(kik_recomputed$correlation, kik_claim$correlation),
  kikuchi_amplitude_criterion_not_met = !kik_recomputed$amplitude_criterion_met && !isTRUE(kik_claim$amplitude_criterion_met),
  kikuchi_profile_stability_passed = isTRUE(stability$profile_stability_passed),
  benchmark_scope_remains_bounded = grepl("No row validates absolute gas-swept BTC", validation_summary$interpretation, fixed = TRUE)
)
benchmark_all_checks_passed <- all(unlist(benchmark_checks, use.names = FALSE))
if (!benchmark_all_checks_passed) {
  failed <- names(benchmark_checks)[!unlist(benchmark_checks, use.names = FALSE)]
  stop("completed benchmark R validation failed: ", paste(failed, collapse = ", "))
}
benchmark_validation <- list(
  schema_version = 1L,
  status = "complete_benchmarks_r_validation",
  backend = "R_only",
  terminal_mode = TRUE,
  check_count = length(benchmark_checks),
  checks = benchmark_checks,
  all_checks_passed = benchmark_all_checks_passed,
  recomputed = list(
    component_verification = list(
      stokes_rmse_m_s = stokes_rmse,
      stokes_normalized_rmse = stokes_normalized_rmse,
      orthogonal_max_velocity_error = orthogonal_max_velocity_error,
      orthogonal_max_position_error_m = orthogonal_max_position_error,
      collision_restitution = collision_restitution,
      maximum_voxel_error_50um = voxel_error_50,
      maximum_voxel_error_25um = voxel_error_25
    ),
    single_orifice = sia_recomputed,
    packed_bed_dispersion = kik_recomputed
  ),
  scope = paste(
    "R independently recomputes the component-verification headlines, the six-position",
    "single-orifice comparison and the selected Kikuchi radial-profile comparison.",
    "These checks retain the stated component-level and bounded-disagreement scope."
  )
)
jsonlite::write_json(
  benchmark_validation,
  file.path(production, "validation_summary", "completed_benchmarks_r_validation.json"),
  pretty = TRUE, auto_unbox = TRUE, digits = 16
)

message("Rendered four completed validation/benchmark figures with the R-only backend.")
