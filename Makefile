# Standalone QSL compiler — these targets mirror the commands verified in
# docs/REVIEW.md §2. Every recipe is a command that was actually run during the
# review pass; `make` itself is not installed on the review host, so the targets
# are transcriptions rather than executions.

CARGO  ?= cargo
PYTHON ?= python

# The one test that reads the monorepo's papers/ tree, which is not exported
# into this repository. Skipped by name, never deleted: see docs/REVIEW.md F1.
SKIP_TEST ?= mir::tests::test_bennett_end_to_end_on_real_programs

.PHONY: all build release test test-skip verify ci clean

all: build

build:
	$(CARGO) build --offline

release:
	$(CARGO) build --release --offline

# Full suite as-is: 154 pass, 1 fails on the missing papers/ directory -> exit 101.
test:
	$(CARGO) test --offline

# The suite as CI runs it: 154 pass, 1 filtered out -> exit 0.
test-skip:
	$(CARGO) test --offline -- --skip $(SKIP_TEST)

verify:
	$(PYTHON) verify.py

ci: build test-skip verify

clean:
	$(CARGO) clean
