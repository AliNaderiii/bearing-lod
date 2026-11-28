# bearing-lod — Paper 2: learnable locally-optimal (score-function) detectors for bearing diagnosis under heavy-tailed noise

Research code for the second paper of A. Naderi & A. Rahmani (work in progress).

* **Idea:** the locally-optimal detector of a weak random (cyclostationary) fault signal in i.i.d. non-Gaussian noise is
  *score nonlinearity g = -f'/f -> band-pass bank -> square law*. The square law of quadratic convolutions (paper 1) is the
  Gaussian special case. A learnable, bounded score layer (LSL) placed before the first convolution targets alpha-stable,
  Class-A and other impulsive interference.
* **Brief / proposal:** `docs/paper2/AGENT_PROMPT_Paper2_EN.md` (English, binding project brief),
  `docs/paper2/Proposal_Paper2_LOD_FA.md` (Persian proposal), `docs/paper2/pilot_detector_auc.json` (pilot numbers).
* **Prototype:** `python scripts/lod_prototype.py selftest` and `python scripts/lod_prototype.py pilot --n 300`.

## Origin
The code base (`phyq/`, `configs/`, `scripts/`, `tests/`) was imported from the paper-1 repository
[AliNaderiii/bearing](https://github.com/AliNaderiii/bearing) at commit `89260b9` (folder `PhyQ-Bearing/`, PhyQ-TransNet,
MSSP submission v10.10f), **without** the paper-1 result files. The original README is kept in `docs/paper1/README_paper1.md`.
All paper-2 additions are opt-in through configuration keys; with default settings the code reproduces paper 1.

## Quick start (Windows, PowerShell)
```
D:\PhyQ-Bearing\.venv\Scripts\Activate.ps1; cd D:\bearing_lod; python -m pytest -q tests; python scripts/lod_prototype.py selftest
```
`configs/paths.yaml` (git-ignored) points to the local datasets and the shared signal cache.
