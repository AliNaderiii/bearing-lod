# Paper 2 pilot and verification artefacts

- `e0_heavytail_v3.json` (feedback 03): E0 rate rows (unchanged method) plus the detector-order comparison at G-SNR −6/−12/−18 dB with an extended clip grid, clip c selected on **validation deflection**, deflection with stratified bootstrap 95% CIs as the primary metric, and grid-boundary flags. Run from a clean tree on the user's PC; the JSON records the git SHA, the dirty flag and the script SHA-256.
- `e0_heavytail_corrected.json`: v2 (feedback 02 fixes). Its detector-order rows are at the AUC ceiling and its selected c lies on the grid boundary; superseded by v3 for H2. The preliminary `results/lod_pilot/e0_heavytail.json` (commit c83cbe8) used an H0-derived scale for H1 and flipped AUC values below 0.5. Do not cite it.
- `diag_nonfinite_smoke2.json`: `scripts/diagnose_nonfinite.py` on the `lod_smoke2` checkpoints (first module with a non-finite output, max |activation| per module, statistical-stream input).
- `config_parity.json`: `scripts/check_config_parity.py` against the paper-1 `config.yaml` files.
