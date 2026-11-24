#!/usr/bin/env python3
"""Second pass: bring the corrected rev-ext passages back to their original length.

The first pass (`paper_revext_text_fix.py`) corrected the numbers but added ~1 kB of prose,
which pushed the body past the 23-page limit (`body:end` moved from p. 23 to p. 24).  This pass
replaces each inserted passage with a shorter one carrying the same facts.  The `old` strings
are taken from the first pass's own `new` values, so they are exact by construction.

Usage:
    python qslc/tests/isa_gap_probe/paper_revext_text_tighten.py [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_revext_text_fix as F  # noqa: E402

ROOT = F.ROOT
PAPER = F.PAPER
FILES = F.FILES
GENERATED = F.GENERATED

R = F.R          # first-pass replacements (old, long_new)
RG = F.R_GENERATED

TIGHT = {}

TIGHT[R[0][1]] = r"""of the 105 eligible sites, over three programs, with the four encoding refusals cleared and
four others in their place, and the confinement refusals falling from fourteen to ten."""

TIGHT[R[2][1]] = r"""discarded lanes, and the fourteen in-place sites are refused for reasons no byte can fix: ten
because the field is observed, four because the write is not invertible --- so the ceiling is
the four register-confined sites, not the eighteen."""

TIGHT[R[3][1]] = r"""the four encoding refusals are cleared and four others take their place: a per-site
measurement moves the three \code{qft} sites and the one \code{qq} site into the encoding
bucket, since neither writes the shared field and the row's own condition refuses them.
Confinement falls from fourteen to ten --- six convolutions and four attentions, each writing a
field something observes. \code{OP\_SUB}, \code{OP\_WSCALE\_INV} and \code{OP\_UNPOOL} did the
realising; \code{OP\_QFT\_INV} moves nothing, needing a shape no site has. The 87 no-operator
refusals are unmoved."""

TIGHT[R[4][1]] = r"""of the 105 sites over 3 of the 18 programs, the four encoding refusals are cleared and four
others take their place, and the confinement refusals fall from fourteen to ten."""

# R6 (index 5) goes back to the original wording: the coverage sentence states the shipped
# partition, and the extra clause is stated in the realisation paragraph instead.
TIGHT[R[5][1]] = R[5][0]

TIGHT[RG[0][1]] = r"""Realisation goes from \textbf{0 to 4} of the 105 sites over \textbf{0
to 3} of the 18 programs; the four encoding refusals are cleared and four take their place, and
the confinement refusals fall from fourteen to ten --- and the three"""

TIGHT[RG[1][1]] = r"""  run against both machines. Realisation goes from 0 to 4 of the 105 eligible sites over 3
  of the 18 programs; the four encoding refusals are cleared and four take their place, and the
  confinement refusals fall from fourteen to ten --- the ceiling the partition predicts."""

TIGHT[RG[2][1]] = r"""sites over 3 of the 18 programs, the four encoding refusals are cleared and four take their
place, and the confinement refusals fall from fourteen to ten. Retrofitting reversibility is
not a compiler problem"""


def main() -> int:
    check = "--check" in sys.argv
    bad = 0
    for f in FILES:
        rel = str(f.relative_to(PAPER))
        text = f.read_bytes().decode("utf-8")
        before = text
        # the table row (R[1]) is already the right length; only the prose is tightened
        pairs = [(long, TIGHT[long]) for _, long in R if long in TIGHT]
        if rel == GENERATED:
            # R[0] (abstract) and R[4] (summary) were rewritten by tighten_body.py on the way to
            # the generated source, so that file carries the R_GENERATED variants instead
            pairs = [(long, TIGHT[long]) for _, long in R
                     if long in TIGHT and long not in (R[0][1], R[4][1])]
            pairs += [(long, TIGHT[long]) for _, long in RG if long in TIGHT]
        applied = 0
        for old, new in pairs:
            n = text.count(old)
            if n != 1:
                print("  !! tighten pattern occurs %d times in %s: %r"
                      % (n, rel, old[:60]))
                bad += 1
                continue
            text = text.replace(old, new)
            applied += 1
        delta = len(text.encode("utf-8")) - len(before.encode("utf-8"))
        if not check and text != before:
            f.write_bytes(text.encode("utf-8"))
            print("  tightened %-56s %+d bytes (%d patterns)" % (rel, delta, applied))
        else:
            print("  ok        %-56s %+d bytes" % (rel, delta))
    print()
    print("VERDICT:", "TIGHTENED" if bad == 0 else "%d PROBLEM(S)" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
