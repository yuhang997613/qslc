#!/usr/bin/env python3
"""Third pass: the minimal-length form of the corrected rev-ext passages.

The first pass fixed the numbers, the second shortened the wording, and the body still ends on
p. 24 because the correction was net-positive in characters.  This pass makes each corrected
passage *shorter* than the sentence it replaced, which is the only way back inside the 23-page
body limit without deleting content elsewhere.  The `old` strings are the second pass's own
output, so they are exact by construction.

Usage:
    python qslc/tests/isa_gap_probe/paper_revext_text_final.py [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_revext_text_fix as F        # noqa: E402
import paper_revext_text_tighten as T    # noqa: E402

PAPER = F.PAPER
FILES = F.FILES
GENERATED = F.GENERATED
R, RG = F.R, F.R_GENERATED

FINAL = {}

# abstract (identified): 178 -> 167 chars
FINAL[T.TIGHT[R[0][1]]] = (
    r"""of the 105 eligible sites, over three programs, with the four encoding refusals cleared and
four in their place, the in-place refusals falling from fourteen to ten.""")

# extension ceiling: 246 -> 180
FINAL[T.TIGHT[R[2][1]]] = (
    r"""discarded lanes, and the fourteen in-place sites are refused for reasons no byte can fix: ten
because the field is observed, four because the write is not invertible at any operand.""")

# realisation paragraph: 585 -> 470
FINAL[T.TIGHT[R[3][1]]] = (
    r"""the four encoding refusals are cleared, while four others take their place and the in-place
refusals fall from fourteen to ten: a per-site measurement moves the three \code{qft} sites and
the one \code{qq} site into the encoding bucket, because neither writes the shared field and the
rule each row needs is not the shape those sites have. Three encodings did the realising
(\code{OP\_SUB} once, \code{OP\_WSCALE\_INV} twice, \code{OP\_UNPOOL} once); \code{OP\_QFT\_INV}
moves nothing. The 87 no-operator refusals are unmoved.""")

# summary: 241 -> 170
FINAL[T.TIGHT[R[4][1]]] = (
    r"""of the 105 sites over 3 of the 18 programs, the four encoding refusals are cleared and four
take their place, and the in-place refusals fall from fourteen to ten.""")

# generated abstract variant
FINAL[T.TIGHT[RG[0][1]]] = (
    r"""Realisation goes from \textbf{0 to 4} of the 105 sites over \textbf{0
to 3} of the 18 programs; the four encoding refusals are cleared and four take their place, the
in-place refusals falling from fourteen to ten --- and the three""")

# generated contribution list
FINAL[T.TIGHT[RG[1][1]]] = (
    r"""  run against both machines. Realisation goes from 0 to 4 of the 105 eligible sites over 3
  of the 18 programs; the four encoding refusals are cleared and four take their place, and the
  in-place refusals fall from fourteen to ten --- the ceiling the partition predicts.""")

# generated summary
FINAL[T.TIGHT[RG[2][1]]] = (
    r"""sites over 3 of the 18 programs, the four encoding refusals are cleared and four take their
place, and the in-place refusals fall from fourteen to ten. Retrofitting reversibility is
not a compiler problem""")


def main() -> int:
    check = "--check" in sys.argv
    bad = 0
    for f in FILES:
        rel = str(f.relative_to(PAPER))
        text = f.read_bytes().decode("utf-8")
        before = text
        pairs = [(o, FINAL[o]) for o in FINAL if o in text]
        for old, new in pairs:
            if text.count(old) != 1:
                bad += 1
                continue
            text = text.replace(old, new)
        want = 4 if rel != GENERATED else 5
        if len(pairs) != want:
            print("  !! %s: applied %d of %d expected patterns" % (rel, len(pairs), want))
            bad += 1
        delta = len(text.encode("utf-8")) - len(before.encode("utf-8"))
        if not check and text != before:
            f.write_bytes(text.encode("utf-8"))
            print("  final     %-56s %+d bytes" % (rel, delta))
        else:
            print("  ok        %-56s %+d bytes" % (rel, delta))
    print()
    print("VERDICT:", "MINIMAL FORM APPLIED" if bad == 0 else "%d PROBLEM(S)" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
