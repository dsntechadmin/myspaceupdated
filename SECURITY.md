# Security scope and maintenance

Reviewed on **29 December 2026**. This is a local astronomy research library,
not a web application. It has no login, server, database, uploaded-file API,
or network listener. Authentication, CSRF, sessions and HTTP headers would
belong to a separate service and have not been invented for this package.
No software is guaranteed to be unhackable.

## Changes made

- Removed shell-based ImageMagick conversion and wildcard PDF processing from
  packaged code and the legacy notebook helper. GIFs use Pillow in process.
- Removed pickle imports, loads and cache writes from supplied notebooks.
  Refit models from trusted numeric data. There is no new object deserializer.
- Cleared notebook outputs and execution metadata, including saved rich HTML.
- Added finite-value, shape, term, tensor and fitted-GMM checks. These checks
  remain active with Python optimisation enabled. Covariances must be symmetric
  and positive definite. A failed fit clears its cached solution.
- Limited animation bin counts and frame counts. Explicit optimizer iteration
  controls are available. None of these is a wall-clock or memory sandbox.
- Refuse to overwrite existing output files. GIF rendering uses a private
  temporary directory followed by exclusive destination creation. Symlink
  replacement of the destination itself is rejected. Output parent directories
  remain caller-controlled and must not be shared with an untrusted writer.
- Kept plotting dependencies optional. Added a public-index uv lock with hashes,
  a hash-pinned uv bootstrap, pinned GitHub Action commits and minimal workflow
  permissions. There is no publish/deploy job and no embedded credential.

## Outstanding optional plotting advisory

**Pillow 13.0.0: CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9.** The advisory lists
versions through 13.0.0 as affected and no patched release as of the review.
The bug can crash a process performing certain ImageMath integer arithmetic
on attacker-controlled image pixels. The generated plots in this package do
not call ImageMath and do not ingest user-supplied TIFF images. This limits
exposure for this specific workflow; it does not patch Pillow or make it safe
for arbitrary image processing in the same environment.

Source: https://github.com/advisories/GHSA-rr9w-vmjp-9cg9

The core-only installation excludes Pillow and Matplotlib. Use it when plotting
is unnecessary. The full dependency audit intentionally reports this finding
and exits unsuccessfully; **no advisory is ignored and no audit failure is
suppressed**. CI's optional plotting audit will remain red until the lock is
updated to a fixed release or the upstream advisory is revised. Other jobs
run independently. Do not treat that expected red audit as a clean result.

## Operational limits

Run as an ordinary user in a virtual environment. Do not run notebooks from
unknown sources, unpickle downloaded models, or expose these routines as an
unrestricted public computation endpoint. NumPy, JAX, SciPy and image libraries
contain native code. Very large or badly conditioned numerical inputs can
consume substantial resources even when all values are finite. A hosted
wrapper would need process isolation, input quotas, timeouts, authentication
and separate security review. No live target or external system was attacked.

Only the synthetic demo and packaged modules are maintained and tested here.
Other notebooks retain old research assumptions and external-data dependencies;
they are not a guarantee of 2026 compatibility. The bundled LaTeX sources were
not executed. No credential or full Git history audit is possible from a source
ZIP with no history.

## Rechecking dependencies

Core audit (no plotting or development dependencies):

```sh
uv export --locked --no-dev --no-emit-project -o audit-core.txt
uv run --no-sync pip-audit --require-hashes --disable-pip -r audit-core.txt
```

Full audit, including the known plotting finding:

```sh
uv export --locked --all-extras --group dev --no-emit-project -o audit-all.txt
uv run --no-sync pip-audit --require-hashes --disable-pip -r audit-all.txt
```

Install the development group first to obtain pip-audit. These commands send
package names and versions to the public vulnerability service. A clean scan
means no known advisories found by that service at that time, not proof of
absence of vulnerabilities. An unavailable audit service is not a clean scan.

When an update is released, review release notes, adjust pyproject bounds if
needed, run `uv lock --upgrade`, and rerun tests and both audits. Review lock
changes before merging. Update the pinned build backend and uv bootstrap too.

## Reporting

For a deployed fork, report privately to its owner through the repository's
private vulnerability-reporting channel, once enabled. Do not publish secrets,
private star-catalogue data or credentials in public issues. This archive does
not establish an upstream security response commitment or a new contact address.
