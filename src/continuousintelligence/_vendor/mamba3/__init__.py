"""Mamba-3 forward kernels from state-spaces/mamba, revision
 a14b1dff0454a3bc27d9eb31355dc01e4b2490ec (Apache-2.0; see LICENSE).

Only forward functions needed for fixed-length MIMO inference are retained.
Imports are relative. Dynamic symbols are cached locally for TileLang 0.1.8.

Added on the branch `trainable-mamba3` of TomRichner/ci, from the same
revision, for training: `mamba3_mimo_bwd.py` (the TileLang backward
kernels), `mamba3_mimo.py` (the autograd function, fixed length only) and
complete copies of the Triton helpers they need (`angle_dt_train.py`,
`mamba3_mimo_utils_train.py`, `utils_train.py`). The forward-only files
that inference uses are unchanged.
"""
