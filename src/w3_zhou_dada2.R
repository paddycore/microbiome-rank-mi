#!/usr/bin/env Rscript
# Week 3 (label-blind): DADA2 for Zhou 2018 (src/w3_zhou.py runs before and after this).
#
# Input:  <work>/trimmed/fwd/ and <work>/trimmed/rev/, each with <run>_1.fastq.gz and <run>_2.fastq.gz (primers removed
#         by `w3_zhou.py trim`; each orientation is filtered, error-modelled and denoised on its own, and the two
#         merged tables are summed per run before chimera removal), or <work>/trimmed/<run>_1/_2 for one orientation
# Output: <work>/seqtab.tsv          one row per run, one column per non-chimeric merged ASV (read by w3_zhou.py map)
#         <work>/dada2_track.tsv     reads kept per run at every stage
#         <work>/dada2_lengths.tsv   ASV length distribution (reads and ASVs per length)
#         <work>/dada2_versions.txt  sessionInfo() and the parameters below
#
# Fixed parameters (the prereg's "archive trimming parameters" step): maxN 0, maxEE (2, 2), truncQ 2, PhiX removed,
# error models learned on 1e8 bases per read direction, samples denoised one at a time (pool = FALSE), pairs merged
# with at least 12 nt of overlap and no mismatch, chimeras removed by consensus. truncLen is chosen from the
# label-blind quality profiles and passed in; truncF + truncR must be at least the amplicon length without primers
# + 12 (V4 515F/806R: 253 nt, the default; V3-V4 341F/805R for the Clooney check: 428).
#
# Usage: Rscript src/w3_zhou_dada2.R <work> <truncF> <truncR> [threads] [amplicon length, default 253]

suppressPackageStartupMessages(library(dada2))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: Rscript src/w3_zhou_dada2.R <work> <truncF> <truncR> [threads]")
work <- path.expand(args[1])
truncF <- as.integer(args[2])
truncR <- as.integer(args[3])
threads <- if (length(args) >= 4) as.integer(args[4]) else TRUE
amplicon <- if (length(args) >= 5) as.integer(args[5]) else 253L
if (truncF + truncR < amplicon + 12) stop(sprintf("truncF + truncR leaves less than 12 nt of overlap on a %d-nt amplicon", amplicon))

trimmed <- file.path(work, "trimmed")
n_reads <- function(x) sum(getUniques(x))

# One orientation: filter, learn errors, denoise, merge. Returns the merged (pre-chimera) table and read counts.
process <- function(dir, tag, truncLen) {
  fnFs <- sort(list.files(dir, pattern = "_1\\.fastq\\.gz$", full.names = TRUE))
  fnRs <- sort(list.files(dir, pattern = "_2\\.fastq\\.gz$", full.names = TRUE))
  runs <- sub("_1\\.fastq\\.gz$", "", basename(fnFs))
  stopifnot(length(runs) > 0, identical(runs, sub("_2\\.fastq\\.gz$", "", basename(fnRs))))
  filt <- file.path(work, "filtered", tag)
  filtFs <- setNames(file.path(filt, paste0(runs, "_F.fastq.gz")), runs)
  filtRs <- setNames(file.path(filt, paste0(runs, "_R.fastq.gz")), runs)
  out <- filterAndTrim(fnFs, filtFs, fnRs, filtRs, truncLen = truncLen, maxN = 0, maxEE = c(2, 2),
                       truncQ = 2, rm.phix = TRUE, compress = TRUE, multithread = threads)
  ok <- file.exists(filtFs) & file.exists(filtRs)
  cat(tag, ":", sum(ok), "of", length(runs), "runs keep reads after filtering (truncLen", truncLen, ")\n")
  track <- data.frame(run = runs, orientation = tag, input = out[, 1], filtered = out[, 2], denoisedF = 0,
                      denoisedR = 0, merged = 0)
  if (sum(ok) == 0) return(list(seqtab = NULL, track = track))
  errF <- learnErrors(filtFs[ok], nbases = 1e8, multithread = threads)
  errR <- learnErrors(filtRs[ok], nbases = 1e8, multithread = threads)
  dadaFs <- dada(filtFs[ok], err = errF, pool = FALSE, multithread = threads)
  dadaRs <- dada(filtRs[ok], err = errR, pool = FALSE, multithread = threads)
  if (sum(ok) == 1) {             # dada() returns a bare object, not a list, for one sample
    dadaFs <- setNames(list(dadaFs), runs[ok])
    dadaRs <- setNames(list(dadaRs), runs[ok])
  }
  mergers <- mergePairs(dadaFs, filtFs[ok], dadaRs, filtRs[ok], minOverlap = 12, maxMismatch = 0)
  if (sum(ok) == 1) mergers <- setNames(list(mergers), runs[ok])
  track[ok, "denoisedF"] <- sapply(dadaFs, n_reads)
  track[ok, "denoisedR"] <- sapply(dadaRs, n_reads)
  track[ok, "merged"] <- sapply(mergers, n_reads)
  list(seqtab = makeSequenceTable(mergers), track = track)
}

set.seed(2026)
if (dir.exists(file.path(trimmed, "fwd"))) {
  # w3_zhou.py trim: forward pairs, and reversed pairs swapped so that _1 starts after the forward primer. _1 of a
  # reversed pair was sequenced as R2, so its truncation length is truncR (and _2's is truncF).
  parts <- list(fwd = process(file.path(trimmed, "fwd"), "fwd", c(truncF, truncR)),
                rev = process(file.path(trimmed, "rev"), "rev", c(truncR, truncF)))
} else {
  parts <- list(all = process(trimmed, "all", c(truncF, truncR)))
}
tables <- Filter(Negate(is.null), lapply(parts, `[[`, "seqtab"))
seqtab <- if (length(tables) > 1) mergeSequenceTables(tables = tables, repeats = "sum") else tables[[1]]
nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = threads)
track <- do.call(rbind, lapply(parts, `[[`, "track"))
track$nonchim <- 0
track$nonchim[match(rownames(nochim), track$run)] <- rowSums(nochim)      # per run, on its first (fwd) row

write.table(nochim, file.path(work, "seqtab.tsv"), sep = "\t", quote = FALSE, col.names = NA)

write.table(track, file.path(work, "dada2_track.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

len <- nchar(colnames(nochim))
lens <- data.frame(length = sort(unique(len)))
lens$asvs <- sapply(lens$length, function(L) sum(len == L))
lens$reads <- sapply(lens$length, function(L) sum(nochim[, len == L, drop = FALSE]))
write.table(lens, file.path(work, "dada2_lengths.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

writeLines(c(sprintf("truncLen = c(%d, %d); amplicon %d nt; maxN = 0; maxEE = c(2, 2); truncQ = 2; rm.phix = TRUE",
                     truncF, truncR, amplicon),
             "learnErrors nbases = 1e8; dada pool = FALSE; mergePairs minOverlap = 12, maxMismatch = 0",
             "removeBimeraDenovo method = consensus; set.seed(2026)", "",
             capture.output(sessionInfo())),
           file.path(work, "dada2_versions.txt"))
cat("runs:", nrow(nochim), " ASVs:", ncol(nochim), " reads kept:", sum(nochim), "of", sum(track$input), "\n")
cat("->", file.path(work, "seqtab.tsv"), "\n")
