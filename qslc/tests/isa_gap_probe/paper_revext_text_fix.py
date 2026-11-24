#!/usr/bin/env python3
"""Correct the Bennett paper's rev-ext numbers after the per-site re-attribution.

The measurement changed which bucket four of the 14 in-place refusals land in, so four
passages that state the old decomposition are now false.  This applies one set of literal
replacements to all three copies of the source (the identified working source, the identified
baseline, and the generated anonymous submission), asserting that each pattern occurs exactly
once in each file, and reporting anything left over.

Bytes in, bytes out: no PowerShell text cmdlet is involved (that round trip mojibakes files in
this repository even with -Encoding utf8).

Usage:
    python qslc/tests/isa_gap_probe/paper_revext_text_fix.py [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "Bennett_Compiler"
FILES = [
    PAPER / "paper.tex",
    PAPER / "submission_PLDI" / "identified_baseline" / "paper.tex",
    PAPER / "submission_PLDI" / "paper.tex",
]

R = []

# R1 -- abstract
R.append((
    r"""of the 105 eligible sites, over three programs, with every encoding refusal cleared and
every in-place refusal and every site that has no inverse operator exactly where it was.""",
    r"""of the 105 eligible sites, over three programs, with the four encoding refusals cleared
and replaced by four refusals no opcode can lift --- a per-site measurement moves them out of
the confinement bucket and into the encoding bucket --- the confinement refusals falling from
fourteen to ten, and every site that has no inverse operator exactly where it was."""))

# R2 -- the table
R.append((
    r"""refused: no encoding                  & 4 & \textbf{0} \\
refused: effect not confined          & 14 & 14 \\""",
    r"""refused: no encoding                  & 4 & \textbf{4} \\
refused: effect not confined          & 14 & 10 \\"""))

# R3 -- why the extension's ceiling is what it is
R.append((
    r"""discarded lanes, and the fourteen in-place sites are refused for a reason no encoding can fix
--- which is why the extension's ceiling is the four register-confined sites and not the
eighteen.""",
    r"""discarded lanes, and the fourteen in-place sites are refused for reasons that are not about
a byte at all --- ten because the field they write is observed, four because the forward write
destroys a value no surviving register determines --- which is why the extension's ceiling is
the four register-confined sites and not the eighteen."""))

# R4 -- the realisation paragraph under the table
R.append((
    r"""and the four sites refused for want of an encoding go to zero --- while the fourteen in-place
refusals and the 87 sites with no inverse operator are exactly where they were. Three
encodings did the realising (\code{OP\_SUB} once, \code{OP\_WSCALE\_INV} twice,
\code{OP\_UNPOOL} once); \code{OP\_QFT\_INV} is implemented and moves nothing, because all
three sites that demand it are in place. That is Section~\ref{sec:demand}'s conclusion,
measured from the other side.""",
    r"""and the four encoding refusals are cleared --- but four other refusals take their place. A
per-site measurement moves the three \code{qft} sites and the one \code{qq} site out of the
confinement bucket and into the encoding bucket: neither operation writes the shared field at
all, and at the operand shape these sites carry the reverse instruction is not an uncompute of
the forward write, so the row's own condition refuses them. Confinement falls from fourteen to
ten --- six convolutions and four attentions, every one of which writes the shared field and is
observed writing it. Three encodings did the realising (\code{OP\_SUB} once,
\code{OP\_WSCALE\_INV} twice, \code{OP\_UNPOOL} once); \code{OP\_QFT\_INV} moves nothing,
because the rule its row needs --- the forward reading the destination it writes --- is not the
shape any of its sites has. That is Section~\ref{sec:demand}'s conclusion, measured from the
other side."""))

# R5 -- the summary paragraph
R.append((
    r"""of the 105 sites over 3 of the 18 programs, every encoding refusal is cleared, every in-place
refusal is exactly where it was, and the injected programs execute and preserve their
observable result.""",
    r"""of the 105 sites over 3 of the 18 programs, every encoding refusal is cleared and replaced by
a refusal no opcode can lift, the confinement refusals fall from fourteen to ten, and the
injected programs execute and preserve their observable result."""))

# R6 -- coverage and caveats
R.append((
    r"""Of those, 14 sites over four opcodes are additionally in place, and 4 sites over three
opcodes are register-confined. The distinction is not cosmetic: for the confined sites an
inverse opcode is the whole requirement, and for the in-place ones it is necessary and
not sufficient.""",
    r"""Of those, the shipped pass refuses 14 sites over four opcodes as in place and 4 sites over
three opcodes as register-confined. The distinction is not cosmetic: for the confined sites an
inverse opcode is the whole requirement, and for the in-place ones it is necessary and not
sufficient. Four of the fourteen are refused twice over --- their forward write destroys a value
no surviving register determines --- which is why the extension realises none of them."""))

STALE = ["go to zero --- while the fourteen", "every in-place refusal is exactly where it was",
         "every in-place refusal and every site that has no inverse operator exactly where",
         "every in-place refusal\nstays put", "every in-place refusal does not\nmove"]

# ``tighten_body.py`` rewrote three of these passages on the way from the identified source to
# the generated anonymous one, so those three have a variant that exists only there.
R_GENERATED = [
    # abstract
    (r"""Realisation goes from \textbf{0 to 4} of the 105 sites over \textbf{0
to 3} of the 18 programs, every encoding refusal is cleared and every in-place refusal
stays put --- and the three sites that run are degenerate at their operands, which is""",
     r"""Realisation goes from \textbf{0 to 4} of the 105 sites over \textbf{0
to 3} of the 18 programs; the four encoding refusals are cleared and replaced by four refusals
no opcode can lift, and the confinement refusals fall from fourteen to ten --- and the three
sites that run are degenerate at their operands, which is"""),
    # contribution list
    (r"""  run against both machines. Realisation goes from 0 to 4 of the 105 eligible sites over 3
  of the 18 programs, every encoding refusal is cleared, and every in-place refusal does not
  move --- which is the ceiling the requirement's own partition predicts.""",
     r"""  run against both machines. Realisation goes from 0 to 4 of the 105 eligible sites over 3
  of the 18 programs; the four encoding refusals are cleared and replaced by four refusals no
  opcode can lift, and the confinement refusals fall from fourteen to ten --- which is the
  ceiling the requirement's own partition predicts."""),
    # summary paragraph
    (r"""sites over 3 of the 18 programs, every encoding refusal is cleared, and every in-place
refusal is exactly where it was. Retrofitting reversibility is not a compiler problem""",
     r"""sites over 3 of the 18 programs, the four encoding refusals are cleared and replaced by
four refusals no opcode can lift, and the confinement refusals fall from fourteen to ten.
Retrofitting reversibility is not a compiler problem"""),
]

GENERATED = "submission_PLDI\\paper.tex"


def main() -> int:
    check = "--check" in sys.argv
    bad = 0
    for f in FILES:
        rel = str(f.relative_to(PAPER))
        if not f.exists():
            print("MISSING", f)
            bad += 1
            continue
        text = f.read_bytes().decode("utf-8")
        before = text
        pairs = list(R) + (list(R_GENERATED) if rel == GENERATED else [])
        if rel == GENERATED:
            # the identified-source variants of the three rewritten passages are not here
            pairs = [p for p in pairs if p not in R or R.index(p) not in (0, 4)]
        for i, (old, new) in enumerate(pairs, 1):
            n = text.count(old)
            if n != 1:
                print("  !! replacement %d occurs %d times in %s" % (i, n, rel))
                bad += 1
                continue
            text = text.replace(old, new)
        left = [s for s in STALE if s in text]
        if left:
            print("  !! stale phrasing still present in %s: %s" % (rel, left))
            bad += 1
        if not check and text != before:
            f.write_bytes(text.encode("utf-8"))
            print("  patched %-58s %d -> %d bytes" % (
                rel, len(before.encode("utf-8")), len(text.encode("utf-8"))))
        else:
            print("  ok      %-58s (unchanged)" % rel)
    print()
    print("VERDICT:", "ALL PATTERNS APPLIED" if bad == 0 else "%d PROBLEM(S)" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
