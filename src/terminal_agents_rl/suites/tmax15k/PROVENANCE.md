# base_intricate.def

Vendored from the TMax repository (`rl_data/containers/base_intricate.def`),
which is licensed Apache-2.0. The published corpus at `allenai/TMax-15K` does
not ship it, but roughly half its tasks were generated against it: their own
`container.def` assumes numpy, scipy, torch-cpu, Pillow, ffmpeg and tesseract
are already installed, and their verifiers import those directly. Without this
layer those tasks build but every verifier fails, which would look like a
policy that cannot solve them.

`tmax_corpus.py` inlines its `%post` as a `base_install.sh` layer. The layer is
byte-identical across every task that needs it, so Docker builds it once and
the rest hit the cache.
