# Paper 2 pilot artefacts

`e0_heavytail_corrected.json` is the corrected paired E0 run. It supersedes the preliminary file `results/lod_pilot/e0_heavytail.json` from commit c83cbe8: that first draft used a scale estimated from unrelated H0 windows for H1 and flipped AUC values below 0.5. Do not cite the preliminary numbers.

The corrected implementation uses per-window MAD normalization separately for every H0/H1 observation, a prespecified increasing-statistic AUC direction (raw AUC, no post-hoc flip), independent H0/H1 noise streams and a stratified two-sample bootstrap CI for AUC. The JSON records seeds, arguments, git HEAD, dirty-tree flag, and the exact source-file SHA-256. The source snapshot used is included in the corresponding patch zip.
