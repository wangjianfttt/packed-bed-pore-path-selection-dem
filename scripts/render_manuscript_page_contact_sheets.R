#!/usr/bin/env Rscript

# Build sequential visual-review contact sheets from PNG-rendered PDF pages.
# PDF rasterization is performed separately with Poppler; this script is the
# R-only presentation step and never edits the manuscript or scientific data.

suppressPackageStartupMessages({
  library(grid)
  library(png)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L || length(args) > 4L) {
  stop(paste(
    "usage: render_manuscript_page_contact_sheets.R",
    "PAGE_DIR OUTPUT_DIR OUTPUT_STEM [EXPECTED_PAGE_COUNT]"
  ))
}

page_dir <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- args[[2]]
output_stem <- args[[3]]
expected_count <- if (length(args) == 4L) as.integer(args[[4]]) else NA_integer_
if (!is.na(expected_count) && expected_count <= 0L) {
  stop("EXPECTED_PAGE_COUNT must be a positive integer")
}
if (!grepl("^[A-Za-z0-9][A-Za-z0-9_.-]*$", output_stem)) {
  stop("OUTPUT_STEM contains unsupported characters")
}

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
files <- list.files(page_dir, pattern = "^page-[0-9]+\\.png$", full.names = TRUE)
if (length(files) == 0L) stop("no page-N.png inputs found")
page_number <- as.integer(sub("^page-([0-9]+)\\.png$", "\\1", basename(files)))
order_index <- order(page_number)
files <- files[order_index]
page_number <- page_number[order_index]
if (anyDuplicated(page_number)) stop("duplicate rendered page number")
if (!identical(page_number, seq_len(length(files)))) {
  stop("rendered page numbers are not continuous from 1")
}
if (!is.na(expected_count) && length(files) != expected_count) {
  stop(sprintf("expected %d pages but found %d", expected_count, length(files)))
}
if (any(file.info(files)$size <= 0)) stop("one or more rendered pages are empty")

pages_per_sheet <- 20L
chunks <- split(seq_along(files), ceiling(seq_along(files) / pages_per_sheet))
outputs <- character(length(chunks))
for (sheet in seq_along(chunks)) {
  indexes <- chunks[[sheet]]
  output <- file.path(output_dir, sprintf("%s_%02d.png", output_stem, sheet))
  outputs[[sheet]] <- output
  png(output, width = 2400, height = 3100, res = 200, bg = "white")
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(5, 4)))
  for (slot in seq_along(indexes)) {
    index <- indexes[[slot]]
    row <- ceiling(slot / 4)
    column <- ((slot - 1) %% 4) + 1
    pushViewport(viewport(layout.pos.row = row, layout.pos.col = column))
    grid.rect(gp = gpar(fill = "white", col = "grey65", lwd = 0.7))
    grid.raster(readPNG(files[[index]]), width = unit(0.96, "npc"),
                height = unit(0.94, "npc"), interpolate = TRUE)
    grid.text(sprintf("p. %d", page_number[[index]]), x = unit(0.03, "npc"),
              y = unit(0.985, "npc"), just = c("left", "top"),
              gp = gpar(fontfamily = "Helvetica", fontsize = 8,
                        fontface = "bold", col = "black"))
    popViewport()
  }
  popViewport()
  dev.off()
}

cat(sprintf(
  "MANUSCRIPT_CONTACT_SHEETS_COMPLETE pages=%d sheets=%d outputs=%s\n",
  length(files), length(outputs), paste(outputs, collapse = ";")
))
