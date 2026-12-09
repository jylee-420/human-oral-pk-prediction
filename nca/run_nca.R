#!/usr/bin/env Rscript
# Consistent NCA extraction of AUC / Cmax / Tmax from literature-digitized
# concentration-time profiles, using the SAME engine as pkrshiny: pkr::NCA().
#
# pkrshiny defaults (server.R):
#   id="SUBJECT", Time="TIME", conc="CONC", adm="Extravascular",
#   uTime="h", uConc="ug/L", uDose="mg", fit = Linear (NCAlog unchecked).
# Our concentrations are ng/mL == ug/L, so uConc="ug/L" makes AUC come out
# in ug/L*h == ng*h/mL, matching the published "AUC [ng*h/mL]" column.

suppressMessages(library(pkr))

args <- commandArgs(trailingOnly = TRUE)
FIT <- ifelse(length(args) >= 1, args[1], "Linear")   # "Linear" or "Log"

prof <- read.csv("pkr_extract/profiles.csv", as.is = TRUE)
ids  <- sort(unique(prof$ID))

cols <- c("CMAX","TMAX","AUCLST","AUCALL","AUCIFO","LAMZHL","LAMZNPT","R2ADJ")
out  <- data.frame(ID = ids)
for (cc in cols) out[[cc]] <- NA_real_
out$status <- "ok"

for (i in seq_along(ids)) {
    id <- ids[i]
    d  <- prof[prof$ID == id, c("ID","TIME","CONC")]
    d  <- d[order(d$TIME), ]
    dose <- prof$DOSE[prof$ID == id][1]

    res <- tryCatch(
        NCA(concData = as.data.frame(d), id = "ID", Time = "TIME", conc = "CONC",
            trt = "", fit = FIT, dose = dose, adm = "Extravascular",
            report = "Table", uTime = "h", uConc = "ug/L", uDose = "mg"),
        error = function(e) { out$status[i] <<- paste0("err:", conditionMessage(e)); NULL }
    )
    if (is.null(res)) next
    r <- res[1, ]
    for (cc in cols) if (cc %in% colnames(r)) {
        v <- suppressWarnings(as.numeric(r[[cc]]))
        out[[cc]][i] <- v
    }
}

outfile <- sprintf("pkr_extract/nca_%s.csv", tolower(FIT))
write.csv(out, outfile, row.names = FALSE)
cat("wrote", outfile, "| compounds:", nrow(out),
    "| errors:", sum(out$status != "ok"), "\n")
