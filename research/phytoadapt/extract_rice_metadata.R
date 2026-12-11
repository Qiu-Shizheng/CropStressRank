args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Expected input RDS and new output directory")
if (!requireNamespace("SeuratObject", quietly = TRUE) || !requireNamespace("jsonlite", quietly = TRUE)) {
  stop("SeuratObject and jsonlite must already be installed")
}
if (dir.exists(args[[2]])) stop("Refusing an existing output directory")
object <- readRDS(args[[1]])
if (!isS4(object) || !("meta.data" %in% slotNames(object))) stop("No Seurat metadata slot")
metadata <- slot(object, "meta.data")
if (!is.data.frame(metadata) || !nrow(metadata)) stop("Empty metadata")
cells <- rownames(metadata)
if (anyNA(cells) || any(!nzchar(cells)) || anyDuplicated(cells)) stop("Invalid cell names")
if (!all(c("TissueSystem", "CellAnnotation") %in% names(metadata))) stop("Author annotation columns absent")
if (any(vapply(metadata, is.list, logical(1)))) stop("Nested metadata column requires explicit review")
metadata <- cbind(author_cell_name = cells, metadata, row.names = NULL)
dir.create(args[[2]], recursive = TRUE)
connection <- gzfile(file.path(args[[2]], "author_cell_metadata.csv.gz"), "wt")
write.csv(metadata, connection, row.names = FALSE, na = "")
close(connection)
summary <- lapply(metadata, function(value) {
  distinct <- unique(as.character(value[!is.na(value)]))
  list(class = class(value), missing = sum(is.na(value)), distinct = length(distinct),
       values = if (length(distinct) <= 100L) as.list(sort(table(value, useNA = "ifany"), decreasing = TRUE)) else NULL)
})
assays <- slot(object, "assays")
assay_summary <- lapply(assays, function(assay) {
  slots <- slotNames(assay)
  list(class = class(assay), slots = slots,
       layers = if ("layers" %in% slots) names(slot(assay, "layers")) else NULL)
})
report <- list(input_basename = basename(args[[1]]), metadata_rows = nrow(metadata),
               columns = summary, assays = assay_summary, raw_count_values_extracted = FALSE,
               exact_raw_barcode_join_completed = FALSE, formal_training_admitted = FALSE,
               versions = list(R = as.character(getRversion()),
                               SeuratObject = as.character(packageVersion("SeuratObject"))))
jsonlite::write_json(report, file.path(args[[2]], "metadata_inventory.json"), pretty = TRUE, auto_unbox = TRUE, null = "null")
cat(jsonlite::toJSON(list(metadata_rows = nrow(metadata), output = basename(args[[2]])), auto_unbox = TRUE), "\n")
