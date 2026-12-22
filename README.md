# h5nav

[![PyPI](https://img.shields.io/pypi/v/h5nav.svg)](https://pypi.org/project/h5nav/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Fast, self-contained **Rust** TUI and CLI for exploring HDF5 files (`.h5`, `.hdf`, `.hdf5`, `.cgns`, `.he5`, `.nc`) on local machines, remote servers, and HPC cluster frontal nodes.

Starting with **v0.2.0**, `h5nav` is a statically linked Rust binary with **zero Python runtime dependencies** (`numpy`, `h5py`, and system `libhdf5.so` are not required). It opens files **read-only by default** and disables advisory file locking on read-only opens so NFS/Lustre/GPFS cluster files open reliably.

## Installation

### Via pip / uv / pipx (recommended)

```bash
pip install h5nav
```

Or run it without installing:

```bash
uvx h5nav simulation.h5
```

### Standalone binary (no Python needed)

Download the prebuilt archive (including static Linux `musl` builds) from the [GitHub Releases](https://github.com/clapeyre/h5nav/releases) page, extract it, and place `h5nav` on your `PATH`.

### From source (Cargo)

Requires a Rust toolchain and CMake (to compile static `libhdf5` with `zlib`, `lzf`, and `blosc` filters):

```bash
cargo install --path .
```

## Interactive TUI

```bash
h5nav simulation.h5
```

Run `h5nav` with no file argument to launch an interactive file picker.

### Key flags

| Flag | Description |
| :--- | :--- |
| `-w`, `--write` | Open read-write (enables deleting objects with `x`/`Del`) |
| `--ascii` | Force pure ASCII box drawing and symbols (legacy SSH terminals) |
| `--no-mouse` | Disable mouse capture |
| `--no-info` | Start with the top File Info summary banner hidden |

Environment compatibility: respects `NO_COLOR`, auto-falls back to ASCII when `TERM=dumb`/`vt100` or locale is non-UTF-8, uses a 16-color ANSI palette, requires no Nerd Fonts, and redraws only on events to save SSH bandwidth.

### Keybindings

| Key | Action |
| :--- | :--- |
| `j`/`k`, `↑`/`↓`, `PgUp`/`PgDn`, `g`/`G` | Move cursor / scroll |
| `l`, `→`, `Enter`, `Space` | Expand group / inspect dataset |
| `h`, `←` | Collapse group / jump to parent |
| `e` / `E` | Expand subtree / collapse all |
| `Tab` | Switch focus between Tree and Inspector |
| `/` | Live filter across the tree (`Esc` clears) |
| `1` / `2` / `3` / `4` | Inspector tabs: Stats / PDF / Data / Attrs |
| `i` / `I` | Toggle top File Info banner / full `h5info` modal |
| `s` | Manually compute stats for very large datasets (>50M elements) |
| `+` / `-` and `L` | Adjust histogram buckets & toggle log scale |
| `[` / `]` and `{` / `}` | Step N-D slice index & active slice axis in Data preview |
| `d` / `t` | Export dataset to `.npy` / `.txt` |
| `y` | Copy current HDF5 path to clipboard (OSC 52, works over SSH) |
| `x` / `Del` | Delete object (only in `--write` mode, with confirmation) |
| `o` | Open file picker |
| `?` | Help overlay |
| `q` / `Ctrl-C` | Quit |

Mouse click, tab selection, info-banner toggle, and scroll wheel work in both panes when supported by your terminal.

## CLI Subcommands (scripting & piping)

```bash
h5nav info  file.h5 [--top 5] [--json]
h5nav tree  file.h5 [PATH] [--depth N] [--ascii]
h5nav ls    file.h5 [PATH] [-l]
h5nav attrs file.h5 [PATH] [--json]
h5nav stats file.h5 <PATH> [--json]
h5nav pdf   file.h5 <PATH> [--bins 10] [--ascii] [--json]
h5nav cat   file.h5 <PATH> [--head N]
h5nav dump  file.h5 <PATH> [-o OUT] [--format npy|txt]
h5nav rm    file.h5 <PATH> [-y]
```

## Development

```bash
make lint     # cargo fmt --check && cargo clippy --all-targets -- -D warnings
make test     # cargo test + Python h5py/numpy interop tests
make build    # cargo build --release
make wheel    # maturin build --release --out dist
```

## License

MIT — Copyright (c) Corentin J. Lapeyre
