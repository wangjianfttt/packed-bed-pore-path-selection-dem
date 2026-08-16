#!/usr/bin/env Rscript

# Check the declared Paper 1 R environment without installing or changing it.

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(1L, 2L) ||
    (length(args) == 2L && args[[2]] != "--strict")) {
  stop("Usage: check_r_runtime_requirements.R REQUIREMENTS_JSON [--strict]")
}
requirements_path <- normalizePath(args[[1]], mustWork = TRUE)
strict <- length(args) == 2L

if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("The jsonlite package is required to read the R environment record")
}
requirements <- jsonlite::fromJSON(requirements_path, simplifyVector = TRUE)
if (!identical(requirements$schema_version, 1L)) {
  stop("Unsupported R environment schema version")
}

declared <- requirements$packages
if (is.null(names(declared)) || any(!nzchar(names(declared)))) {
  stop("The R environment record has malformed package declarations")
}
missing_packages <- names(declared)[!vapply(
  names(declared), requireNamespace, logical(1), quietly = TRUE
)]
if (length(missing_packages) > 0L) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

capability_names <- as.character(requirements$required_capabilities)
available_capabilities <- capabilities(capability_names)
missing_capabilities <- capability_names[is.na(available_capabilities) | !available_capabilities]
if (length(missing_capabilities) > 0L) {
  stop("Missing required R capabilities: ", paste(missing_capabilities, collapse = ", "))
}

installed_versions <- vapply(
  names(declared),
  function(package) as.character(utils::packageVersion(package)),
  character(1)
)
version_mismatches <- names(declared)[installed_versions != as.character(declared)]
r_version <- as.character(getRversion())
if (strict && r_version != requirements$tested_r_version) {
  stop(
    "R version differs from the tested environment: installed=", r_version,
    ", tested=", requirements$tested_r_version
  )
}
if (strict && length(version_mismatches) > 0L) {
  detail <- paste(
    paste0(
      version_mismatches, "=", installed_versions[version_mismatches],
      " (tested ", declared[version_mismatches], ")"
    ),
    collapse = "; "
  )
  stop("R package versions differ from the tested environment: ", detail)
}

cat("R runtime requirements passed\n")
cat("mode:", if (strict) "strict" else "availability", "\n")
cat("R:", r_version, "\n")
for (package in sort(names(installed_versions))) {
  cat(package, ":", installed_versions[[package]], "\n")
}
cat("capabilities:", paste(capability_names, collapse = ","), "\n")
