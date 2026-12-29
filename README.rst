myspace — 2026 maintenance edition
==================================

A local scientific Python package for finding position-dependent transformations
of stellar velocity distributions. This is an updated edition of the astronomy
project ``adrn/myspace``; it is not a social networking application.

This edition preserves the original authorship and MIT licence. It is an
independent maintenance update, not an upstream release.

Quick start
-----------

Use Python 3.12 for the locally tested configuration. From the extracted project
directory on macOS or Linux::

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --require-hashes --only-binary=:all: -r requirements-bootstrap.txt
    uv sync --locked --no-dev
    uv run --no-sync python examples/demo.py

On Windows, create the environment with ``py -3.12 -m venv .venv`` and activate
it with ``.venv\Scripts\Activate.ps1`` in PowerShell. The Windows and macOS builds
have not been executed in this review. JAX must supply a compatible CPU wheel
for your platform. GPU installation and execution are not validated.

The core installation does not install plotting packages. Optional plotting::

    uv sync --locked --no-dev --extra plot

Before enabling plotting, read ``SECURITY.md``: the currently available Pillow
release has one unpatched advisory, in an ImageMath operation this project does
not use. For the smallest dependency surface, keep the core-only installation.

A conventional installation is also supported with ``python -m pip install .``
or ``python -m pip install '.[plot]'``. These resolve versions within declared
ranges; they do not reproduce ``uv.lock``. Do not install this edition with a
bare ``pip install myspace`` command, which may select a different distribution.

Example
-------

Use a fitted full-covariance, three-dimensional scikit-learn GaussianMixture::

    from myspace import MySpace

    model = MySpace(reference_gmm, terms=["x", "xv", "xx"])
    result, tensors = model.fit(train_x, train_v, maxiter=1000)
    if not result.success:
        raise RuntimeError(result.message)
    adjusted_v = model.get_model_v(test_v, test_x)

Position and velocity inputs are finite, real arrays of shape ``(N, 3)``. Keep
units consistent between training and prediction. Empty data are accepted for
transformation but rejected for fitting. For derivatives, use
``model.objective_and_grad(p, velocities, positions)``; public methods validate
concrete arrays and cannot themselves be wrapped in ``jax.jit`` or ``jax.grad``.
Internal differentiation and fitting use JAX. Double precision is scoped to
package operations, rather than changing the process-wide JAX configuration.

Plotting
--------

``myspace.plot.WedgeAnimation`` accepts Astropy coordinates and quantities.
``myspace.jason_plot`` retains the original three plotting function names,
with corrected model calls and in-process GIF output. Its position arrays use
kpc and velocity arrays use km/s. Model coefficients passed to those functions
must also have been trained using those units.

``make_hexplot`` accepts ``output_path=...``. Animation helpers accept
``output_dir=...``, ``fps=...`` and ``frames=...``. Outputs refuse to overwrite
existing files, including symlinks. ``save_animation(animation, 'output.gif')``
provides the same protection for WedgeAnimation results. PDF frame intermediates
and ImageMagick are no longer used. A failed filesystem write can still leave a
partial file; remove it explicitly or choose another output directory.

Research scope
--------------

The ``xv`` component is the original linear approximation in a trace-free
matrix basis, not an exact exponential. The objective remains mean negative
reference log likelihood; it does not add a transformation Jacobian. The
quadratic tensor symmetry bug is fixed, so ``xx`` results can differ from the
old code. These changes do not establish the scientific validity of any
particular inference; review units, assumptions, convergence and conditioning.

``examples/demo.py`` is a small, reproducible example without external data.
``notebooks/Demo.ipynb`` is the maintained synthetic notebook. Other notebooks
remain historical research records, with outputs, object-cache loading and
shell conversion removed. They depend on external catalogues and research
packages and are not covered by the compatibility claim. The original paper
sources in ``text/`` are retained without changes or a LaTeX build.

Development
-----------

Install the complete test environment and run checks::

    uv sync --locked --extra plot --group dev
    uv run --no-sync pytest --cov=myspace
    uv run --no-sync ruff check .
    uv run --no-sync ruff format --check .
    uv run --no-sync bandit -r myspace examples
    uv build
    uv run --no-sync twine check dist/*

The GitHub workflow pins action commits, uses read-only permissions, avoids
persisted checkout credentials, and defines tests for Python 3.12–3.14. It has
not run on GitHub yet. Weekly Dependabot checks are configured for uv and
GitHub Actions. Branch protection, account MFA, secret scanning and repository
permissions must be configured by the repository owner after uploading.

``VALIDATION.md`` records checks actually run and their limitations.
``CHANGELOG.md`` lists behaviour changes. ``SECURITY.md`` describes the threat
model, dependency advisory and upgrade process. No GitHub repository was
created or changed as part of the ZIP update.

Authors and licence
-------------------

Original authors: Adrian Price-Whelan, David W Hogg, and Jason Hunt.

Copyright 2018–2020 the original authors. Distributed under the MIT License in
``LICENSE.rst``; the original notice is retained unchanged.
