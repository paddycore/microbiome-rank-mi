#!/usr/bin/env Rscript
# Week 3 (label-blind): DADA2 for Zhou 2018 (src/w3_zhou.py runs before and after this).
#
# Input:  <work>/trimmed/<run>_1.fastq.gz, <run>_2.fastq.gz   (primers removed by `w3_zhou.py trim`)
# Output: <work>/seqtab.tsv          one row per run, one column per non-chimeric merged ASV (read by w3_zhou.py map)
#         <work>/dada2_track.tsv     reads kept per run at every stage
#         <work>/dada2_lengths.tsv   ASV length distribution (reads and ASVs per length)
#         <work>/dada2_versions.txt  sessionInfo() and the parameters below
#
# Fixed parameters (the prereg's "archive trimming parameters" step): maxN 0, maxEE (2, 2), truncQ 2, PhiX removed,
# error models learned on 1e8 bases per read direction, samples denoised one at a time (pool = FALSE), pairs merged
# with at least 12 nt of overlap and no mismatch, chimeras removed by consensus. truncLen is chosen from the
# label-blind quality profiles and passed in; the V4 amplicon without primers is ~253 nt, so truncF + truncR must be
# at least 253 + 12.
#
# Usage: Rscript src/w3_zhou_dada2.R <work> <truncF> <truncR> [threads]

suppressPackageStartupMessages(library(dada2))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: Rscript src/w3_zhou_dada2.R <work> <truncF> <truncR> [threads]")
work <- path.expand(args[1])
truncF <- as.integer(args[2])
truncR <- as.integer(args[3])
threads <- if (length(args) >= 4) as.integer(args[4]) else TRUE
if (truncF + truncR < 253 + 12) stop("truncF + truncR leaves less than 12 nt of overlap on a 253-nt amplicon")

trimmed <- file.path(work, "trimmed")
filt <- file.path(work, "filtered")
fnFs <- sort(list.files(trimmed, pattern = "_1\\.fastq\\.gz$", full.names = TRUE))
fnRs <- sort(list.files(trimmed, pattern = "_2\\.fastq\\.gz$", full.names = TRUE))
runs <- sub("_1\\.fastq\\.gz$", "", basename(fnFs))
stopifnot(length(runs) > 0, identical(runs, sub("_2\\.fastq\\.gz$", "", basename(fnRs))))
filtFs <- setNames(file.path(filt, paste0(runs, "_F.fastq.gz")), runs)
filtRs <- setNames(file.path(filt, paste0(runs, "_R.fastq.gz")), runs)

set.seed(2026)
out <- filterAndTrim(fnFs, filtFs, fnRs, filtRs, truncLen = c(truncF, truncR), maxN = 0, maxEE = c(2, 2),
                     truncQ = 2, rm.phix = TRUE, compress = TRUE, multithread = threads)
ok <- file.exists(filtFs) & file.exists(filtRs)
cat(sum(ok), "of", length(runs), "runs keep reads after filtering\n")

errF <- learnErrors(filtFs[ok], nbases = 1e8, multithread = threads)
errR <- learnErrors(filtRs[ok], nbases = 1e8, multithread = threads)
dadaFs <- dada(filtFs[ok], err = errF, pool = FALSE, multithread = threads)
dadaRs <- dada(filtRs[ok], err = errR, pool = FALSE, multithread = threads)
if (sum(ok) == 1) {               # dada() returns a bare object, not a list, for one sample
  dadaFs <- setNames(list(dadaFs), runs[ok])
  dadaRs <- setNames(list(dadaRs), runs[ok])
}
mergers <- mergePairs(dadaFs, filtFs[ok], dadaRs, filtRs[ok], minOverlap = 12, maxMismatch = 0)
if (sum(ok) == 1) mergers <- setNames(list(mergers), runs[ok])
seqtab <- makeSequenceTable(mergers)
nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = threads)
rownames(nochim) <- runs[ok]

write.table(nochim, file.path(work, "seqtab.tsv"), sep = "\t", quote = FALSE, col.names = NA)

n_reads <- function(x) sum(getUniques(x))
track <- data.frame(run = runs, input = out[, 1], filtered = out[, 2], denoisedF = 0, denoisedR = 0, merged = 0,
                    nonchim = 0)
track[ok, "denoisedF"] <- sapply(dadaFs, n_reads)
track[ok, "denoisedR"] <- sapply(dadaRs, n_reads)
track[ok, "merged"] <- sapply(mergers, n_reads)
track[ok, "nonchim"] <- rowSums(nochim)
write.table(track, file.path(work, "dada2_track.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

len <- nchar(colnames(nochim))
lens <- data.frame(length = sort(unique(len)))
lens$asvs <- sapply(lens$length, function(L) sum(len == L))
lens$reads <- sapply(lens$length, function(L) sum(nochim[, len == L, drop = FALSE]))
write.table(lens, file.path(work, "dada2_lengths.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

writeLines(c(sprintf("truncLen = c(%d, %d); maxN = 0; maxEE = c(2, 2); truncQ = 2; rm.phix = TRUE", truncF, truncR),
             "learnErrors nbases = 1e8; dada pool = FALSE; mergePairs minOverlap = 12, maxMismatch = 0",
             "removeBimeraDenovo method = consensus; set.seed(2026)", "",
             capture.output(sessionInfo())),
           file.path(work, "dada2_versions.txt"))
cat("runs:", sum(ok), " ASVs:", ncol(nochim), " reads kept:", sum(nochim), "of", sum(out[, 1]), "\n")
cat("->", file.path(work, "seqtab.tsv"), "\n")
