# Security policy

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting for this repository rather
than opening a public issue with exploit details.

## Dependency constraints

The conversion toolchain uses the PyTorch version pinned by the current
`coreai-torch` test extra. The lockfile also pins patched versions of Pillow,
filelock, and setuptools. Keep these pins aligned when updating the converter,
and verify that updated dependencies are available for Apple Silicon and Linux
CI.

Avoid running untrusted model code, checkpoints, build trees, or Python scripts
in the conversion environment.
