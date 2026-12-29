# Validation record — 29 December 2026

Source: the uploaded `myspace-main.zip`, containing the astronomy package
originally attributed to Adrian Price-Whelan, David W Hogg and Jason Hunt.
The original uploaded archive and its MIT licence were not modified.

## Environment

Linux x86_64, CPython 3.12.16, CPU JAX. The complete test environment was
installed using `uv sync --locked --extra plot --group dev` from the included
public-PyPI lock. macOS, Windows, GPUs, Python 3.13 and Python 3.14 have not
been executed locally. The GitHub matrix for 3.12–3.14 is configuration only;
no remote CI run or repository settings change was performed.

| Component | Tested version |
| --- | --- |
| NumPy | 2.6.0 |
| SciPy | 1.18.1 |
| JAX / JAXlib | 0.12.2 / 0.12.2 |
| scikit-learn | 1.10.0 |
| Astropy | 8.0.3 |
| Matplotlib | 3.11.2 |
| Pillow (optional, advisory below) | 13.0.0 |
| pytest | 9.2.0 |
| Ruff | 0.17.8 |
| Bandit | 1.9.4 |
| pip-audit | 2.10.1 |
| uv | 0.13.15 |

## Completed checks

| Check | Observed result |
| --- | --- |
| Full regression suite | 75 passed; 1 environment warning |
| Coverage | 100% measured statement and branch coverage of packaged modules (376 statements, 124 branches) |
| Likelihood correctness | Compared every supported term combination with scikit-learn score_samples |
| Gradient correctness | Compared JAX derivatives with central finite differences, including all terms together |
| Quadratic tensors | Verified symmetry, direct contraction, and NumPy/JAX agreement |
| Fitting | Recovered a known linear correction; failed fits clear cached tensors |
| Validation | Rejected malformed, nonfinite and incompatible data/models/tensors; overflow rejected |
| Optimised Python | Invalid data still raise ValueError under `python -O` |
| Plotting | Exercised supplied axes, empty histograms, wraparound and both WedgeAnimation interfaces |
| Output safety | Generated actual GIF/PDF files; existing files and destination symlinks refused; shell metacharacters treated as filename text |
| Command-line demo | Converged in 6 iterations; objective improved from 2.815035 to 2.779332 |
| Synthetic notebook | All 12 code cells executed, excluding the display-only matplotlib magic; fit converged |
| Historical notebook hygiene | All 10 notebooks have cleared output; no legacy pickle/joblib caches or os.system calls remained; code syntax parsed after notebook magics were stripped |
| Ruff lint and formatting | Passed |
| Bandit | Zero findings and zero scan errors for myspace and examples |
| Core dependency audit | 11 resolved packages checked; zero known vulnerabilities; no skipped packages |
| Full dependency audit | 80 resolved packages checked; one known Pillow vulnerability; no skipped packages |
| Distribution build | Source distribution and wheel built without Git metadata; both passed Twine metadata/README validation |
| Fresh wheel installation | Core dependencies installed with hashes into a separate environment; installed wheel ran the synthetic example with isolated imports |
| Optional dependency isolation | Pillow, Matplotlib and Astropy were absent from the fresh core-only environment |
| Licence | Original MIT licence preserved byte-for-byte in source and wheel |
| Targeted credential scan | No private-key headers, GitHub tokens or AWS access-key patterns found in project text; not a full history/credential audit |

The single test warning was joblib failing to discover physical core count in
the execution container and falling back to the logical count. It did not
cause a test failure. Coverage is execution coverage, not a proof of security
or scientific correctness for arbitrary inputs.

## Outstanding finding

The full dependency audit exits with status 1 because Pillow 13.0.0 has
**CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9**, with no patched release listed.
This concerns ImageMath arithmetic on certain image pixels; this project's
plotting code does not call ImageMath. Plotting remains optional and the finding
is not suppressed. See SECURITY.md for scope and upgrade instructions. The full
CI audit is expected to fail until the dependency/advisory is updated.

The nine historical notebooks beyond Demo.ipynb were not run against real
catalogues. Their external-data requirements and research assumptions remain.
The paper's LaTeX sources were not built. No remote penetration test, full Git
history review, account hardening, deployment review or platform-wide security
certification was performed.

## Reproduction

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements-bootstrap.txt
uv sync --locked --extra plot --group dev
uv run --no-sync pytest --cov=myspace --cov-report=term-missing
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync bandit -r myspace examples
uv run --no-sync python examples/demo.py
uv build
uv run --no-sync twine check dist/*
```

Dependency audit commands are in SECURITY.md. Raw audit results are included
under validation/; the advisory description includes upstream technical details.

## Primary references consulted

- Python packaging metadata: https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
- Removed JAX index-update functions: https://docs.jax.dev/en/latest/jax.ops.html
- Scoped 64-bit mode: https://docs.jax.dev/en/latest/_autosummary/jax.enable_x64.html
- Matplotlib PillowWriter: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
- GitHub workflow security: https://docs.github.com/en/actions/reference/security/secure-use
- Current Pillow advisory: https://github.com/advisories/GHSA-rr9w-vmjp-9cg9
