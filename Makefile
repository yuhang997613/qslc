.PHONY: verify build test test-full check metadata fmt-check clean

CARGO ?= cargo

# Repository self-check: provenance hashes, Python syntax, README links.
verify:
	python verify.py

# Resolve the standalone workspace manifest (qslc is the only member).
metadata:
	$(CARGO) metadata --no-deps --format-version 1

build:
	$(CARGO) build --workspace

# One test in the crate needs the monorepo's papers/ corpus
# (mir::tests::test_bennett_end_to_end_on_real_programs); it is skipped here
# and documented in docs/REVIEW.md (finding F1). Use `make test-full` to see it.
test:
	$(CARGO) test --workspace --all-targets -- --skip mir::tests::test_bennett_end_to_end_on_real_programs

# Full suite, including the monorepo-dependent test. Expected to fail in this
# repository until the papers/ fixture is shipped with the slice.
test-full:
	$(CARGO) test --workspace --all-targets

# Informational only: the sources are not rustfmt-clean, and the stable
# toolchain may not have the rustfmt component installed.
fmt-check:
	$(CARGO) fmt --check

check: metadata build test verify

clean:
	$(CARGO) clean
