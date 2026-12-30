# Reproducible dependencies

The Rust build requires Rust 1.95+. Cargo fetches our Burn fork from
<https://github.com/mahogny/burn> at the revision pinned in `Cargo.toml`, so no local
checkout is needed. To move to a newer fork revision, change both `rev` values. Burn is
deliberately pinned to `=0.23.0-pre.4`: a caret prerelease constraint can select a
later release and silently leave the local patch unused. `Cargo.lock` is tracked for
reproducible CLI builds. Use `--locked`; library consumers need their own lockfile.

## Prepare a fresh checkout

```sh
cargo check --locked --all-targets
cargo audit --file Cargo.lock
```

## Changes on 2026-12-30

- The Burn fork now comes from GitHub instead of `../../forks/burn`, at the same revision.
- Updated all semver-compatible dependencies, and `indicatif` to 0.18, which drops the
  unmaintained `number_prefix`.

The lockfile audits with zero vulnerabilities on 2026-12-30. Warnings remain for
unmaintained packages (bincode, chrono, paste, unsafe-libyaml).

## Changes on 2026-12-29

- Moved from Burn 0.22.0-pre.2 to our fork's `main`, based on 0.23.0-pre.4.
- The November security backports are no longer needed. Upstream Burn and CubeCL now
  use `rusqlite` 0.41 and `libsqlite3-sys` 0.39.1 themselves, so the CubeCL patch,
  the `../cubecl-security` checkout and the `patches/` directory are gone.
- The `libtorch` feature is gone, because Burn removed its LibTorch backend.
- `llvm-sys` must stay at 231.0.1: 231.0.6 hides functions that `pliron-llvm` 0.20
  needs, which breaks CUDA builds. Our Burn fork pins it.

## Applications consuming YOLO

Cargo ignores dependency-level `[patch]` tables. The application must repeat the
Burn and Burn Store patches from this manifest in its own workspace root.

Applications that pin an earlier YOLO revision are unaffected by this update, and
do not get its dependency fixes until they move their pins.
