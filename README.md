# QSL Compiler (Rust)

Standalone Rust compiler for QSL: lexer, parser, HIR/MIR/LIR, QIS2 emitter and pipeline simulator.

> One repository, one subproject. Part of a fine-grained portfolio extracted
> from the WeaveSummer monorepo (source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`).

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `qslc` | 268 | 2631 KiB |

268 files, 2.6 MiB.

## Quick start

```bash
git clone https://github.com/yuhang997613/qslc.git
cd qslc
python verify.py
```

## Verification

`python verify.py` checks every file hash in `PROVENANCE.json`, compiles the
Python sources and resolves README links. CI runs the same check.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every file's
source path, source hash and export hash is recorded in `PROVENANCE.json`.

## License

MIT.
