# 0.2.0 maintenance edition — 29 December 2026

This version labels the supplied modernised archive, not an upstream release.
Original copyright and licence are unchanged.

- Replaced setup.py/setup.cfg and Git-dependent version generation with static
  PEP 621 metadata in pyproject.toml. Source ZIPs build without Git metadata.
- Set Python target range to 3.12–3.14. Locally verified on Linux/Python 3.12.16;
  the other interpreter targets are configured in CI, not locally verified.
- Updated the runtime to NumPy 2.6.0, SciPy 1.18.1, JAX/JAXlib 0.12.2 and
  scikit-learn 1.10.0 in uv.lock. Declared scikit-learn explicitly. Moved
  Astropy/Matplotlib/Pillow to the optional plot extra and removed unnecessary
  gala/galpy dependencies from packaged plotting functions.
- Replaced removed JAX index-update APIs. Corrected quadratic tensor symmetry
  between the NumPy and JAX paths. This changes erroneous historical xx fits.
- Validate inputs, copy GMM arrays and derive precisions from validated
  covariances. Reject duplicate/unknown terms and non-3D models explicitly.
  The original implementation implicitly assumed three dimensions.
- Removed the mutable default term list. Canonical parameter order remains
  x, xv, xx, irrespective of the input term ordering.
- Scoped JAX 64-bit mode, added convergence controls, rejected numerical
  overflow, and clear cached tensors on failed fits. Public validation methods
  now accept concrete data; objective_and_grad is the supported derivative API.
- Fixed supplied-axes handling, angular wraparound, and empty logarithmic plots.
  Built-in magma_r/viridis colormaps replace gala-specific maps. Colour scales
  are based on full-panel counts for stability across frames.
- Fixed undefined plotting variables and legacy positional model calls.
  Corrected hexagon centre selection. Hex panels show counts rather than a
  separately normalised density for each region. New regression tests exercise
  populated and empty regions.
- GIF output uses Pillow and private temporary files. Shell commands and PDF
  conversion intermediates are removed. Existing files are not overwritten;
  choose a new output filename/directory when rerunning.
- Removed executable object caches and saved notebook outputs. Updated the
  self-contained demo; clearly labelled other notebooks as historical.
- Added numerical, validation, plotting and output-protection tests, linting,
  security scans, dependency auditing and pinned CI actions.
- Outstanding: Pillow's optional ImageMath advisory has no published fixed
  release. It is reported by the full audit and is not suppressed; see SECURITY.md.
