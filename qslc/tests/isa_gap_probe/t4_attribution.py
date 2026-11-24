#!/usr/bin/env python3
"""T4 + final count: for each of the 14 shipped `in_place` refusals, which layer refuses it?

The handover decomposes a refusal into three layers:

  1. encoding      -- does an inverse OPCODE exist?
  2. reversibility -- does the inverse FUNCTION exist, from the state the forward leaves?
  3. observability -- is the resource the forward modified actually dead afterwards?

This probe takes the pinned shipped partition (ISA_GAP.json: 14 sites with outcome `in_place`),
re-evaluates each site against the opt-in extension with the *corrected* resource model and the
*corrected* row conditions, and reports for every site:

  * `writes_psi`            which resource the forward operation actually modifies;
  * `layer2_refusal`        the extension's encodability table says there is no inverse to emit
                            at this site's own operand shape (so the inverse FUNCTION does not
                            exist from the surviving state) -- with the row condition named;
  * `layer3_refusal`        the resource the forward modified is observed afterwards;
  * `deciding_layer`        the layer the pass reports the site under;
  * `rev_ext_outcome`       the bucket the compiler now puts it in.

Output: papers/Bennett_Compiler/REV_EXT_SITE_ATTRIBUTION.json

Usage:
    python qslc/tests/isa_gap_probe/t4_attribution.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "papers" / "Bennett_Compiler"
sys.path.insert(0, str(PAPER))

import measure_isa_gap as M  # noqa: E402

# Why each forward operation has no inverse to emit, at the operand its corpus sites carry.
# Each string is the row condition in `inverse_lir_gated`, i.e. the reason the table returns
# None, not a summary judgement.
LAYER2_REASON = {
    "wconv": ("the forward map on psi is not injective: `exec_wconv` computes a truncated "
              "correlation (`(acc >> 8) & 0xFFFF`) of the old field, which destroys "
              "information, so no instruction sequence recovers the field.  The exact recovery "
              "is the OP_PSI_SAVE/OP_PSI_RESTORE 0x1E/0x1F snapshot pair and its 512-bit "
              "shadow field, which this extension does not implement"),
    "watt": ("the forward map is `psi := psi * hd` with hd = the instruction's own immediate; "
             "it is a bijection of the 16-bit lane only when hd is ODD.  Every corpus site has "
             "hd = 8 (even), which loses v2(8) = 3 low bits per lane -- 16 lanes x 3 bits x 2 "
             "components = 96 bits of state that the forward neither records nor the extension "
             "saves"),
    "qft": ("the forward executes as `gpr[rd] = gpr[rs1] * f`, a function of the SOURCE alone, "
            "so rd's previous value is destroyed and is not a function of any surviving "
            "register.  The pair is an uncompute only in the in-place shape `rd == rs1`, which "
            "no corpus site has; measured in T3_INVERSE_SHAPE.json"),
    "qq": ("the forward executes as `gpr[rd] = gpr[rs1]`, a copy of the SOURCE, so rd's "
           "previous value is destroyed and is not a function of any surviving register.  This "
           "is the rule the proposal's own cost model already applies to this row "
           "(inverse_surface/cost/COST_MODEL.md:87): 'the destination's pre-value is not a "
           "function of any surviving register, so ... classified no inverse'"),
}
LAYER3_REASON = {
    "psi_observed": ("the forward writes the shared 16-lane psi array and a later operation "
                     "observes psi, so undoing the write here would change what that later "
                     "operation sees"),
    "psi_observed_through_a_back_edge": (
        "the forward writes the shared 16-lane psi array and a later *iteration* of the "
        "enclosing loop observes psi, so undoing the write here would change what that "
        "iteration sees; the observation is reachable only through the loop's back edge"),
    "gpr_live": "the destination register is read after the site",
    "gpr_live_through_a_back_edge": (
        "the destination register is read at the top of the enclosing loop, i.e. on the next "
        "iteration, through the back edge -- so the site's write is live even though nothing "
        "after it in the instruction list reads it"),
}


def linear_resource_is_dead_after(insts, idx, op, func, dest):
    """`resource_is_dead_after` as it stood before the loop-aware rule: the same resource model,
    but "later" means later in the instruction list.  Used here only to attribute which refusals
    the control-flow question added, so that the change is visible in the artifact rather than
    folded into the totals.
    """
    writes = ((op == "MWop") or (op == "MQop" and func not in M.GPR_ONLY_QOP))
    if not writes:
        return not M.used_after(insts, dest, idx)
    for later in insts[idx + 1:]:
        if ((later["op"] == "MWop" and later["func"] != "wsync")
                or (later["op"] == "MQop" and later["func"] not in M.GPR_ONLY_QOP)):
            return False
        if later["op"] == "MRet" and later["src1"] and M.is_wave_name(later["src1"], insts):
            return False
    return True


def loop_of(insts, idx):
    """The innermost back-edge interval [head, tail] containing `idx`, or None."""
    labels = M.label_index(insts)
    best = None
    for i, inst in enumerate(insts):
        if inst["op"] in ("MJmp", "MBranch") and inst["target"]:
            t = labels.get(inst["target"])
            if t is not None and t <= i and t <= idx <= i:
                if best is None or (i - t) < (best[1] - best[0]):
                    best = (t, i, inst["target"])
    return None if best is None else {"head": best[0], "tail": best[1], "target": best[2]}


def reachable_observers(insts, idx, writes, dest):
    """Every reachable instruction that observes the resource the site wrote."""
    seen = M.reachable_after(insts, idx)
    out = []
    for j, x in enumerate(insts):
        if seen is not None and not seen[j]:
            continue
        if writes:
            if ((x["op"] == "MWop" and x["func"] != "wsync")
                    or (x["op"] == "MQop" and x["func"] not in M.GPR_ONLY_QOP)):
                out.append({"index": j, "op": x["op"], "func": x["func"], "kind": "reads_psi"})
        elif x["src1"] == dest or x["src2"] == dest:
            out.append({"index": j, "op": x["op"], "func": x["func"],
                        "kind": "reads_%s" % dest})
    return out


def main() -> int:
    pinned = json.loads((PAPER / "ISA_GAP.json").read_text(encoding="utf-8"))
    ext = json.loads((PAPER / "ISA_GAP_REV_EXT.json").read_text(encoding="utf-8"))
    ext_by_prog = {p["program"]: p for p in ext["programs"]}
    tmp = Path(tempfile.mkdtemp(prefix="t4_attr_"))

    sites_out = []
    for p in pinned["programs"]:
        inplace = [s for s in (p.get("sites") or []) if s["outcome"] == "in_place"]
        if not inplace:
            continue
        name = p["program"]
        path = ROOT / p["source"].replace("\\", "/")
        if not path.exists():
            hits = M.resolve(name)
            path = hits[0]
        mir_path = tmp / (name.replace(".", "_") + ".mir")
        rep, emitted, err, _cmd = M.run_bennett(path, mir_path, True)
        assert err is None, (name, err)
        original = M.strip_pass_artifacts(emitted)
        # the extension run's own partition, site by site
        ext_sites = {s["index"]: s for s in
                     M.classify_sites(original, True)}
        for s in inplace:
            inst = original[s["index"]]
            writes = inst["op"] == "MWop"
            dead_ext = M.resource_is_dead_after(
                original, s["index"], inst["op"], inst["func"], inst["dest"], True)
            rev = M.INVERSE_OF.get((inst["op"], inst["func"]))
            if rev is None:
                rev = M.INVERSE_OF_OP_KEYED.get(inst["op"])
            rev = rev[0] if rev else None
            enc = M.inverse_lir_gated(inst["func"], rev, inst["imm"],
                                      inst["dest"], inst["src1"], True) if rev else None
            l2 = rev is not None and enc is None
            l3 = not dead_ext
            outcome = ext_sites[s["index"]]["outcome"]
            sites_out.append({
                "program": name, "source": p["source"], "mir_index": s["index"],
                "forward_op": inst["op"], "forward_func": inst["func"],
                "forward_imm": inst["imm"], "dest": inst["dest"], "src1": inst["src1"],
                "reverse_operator": rev,
                "writes_psi": writes,
                "layer2_refusal": l2,
                "layer3_refusal": l3,
                "encoding_available": enc,
                # the pass asks the resource question first (mir.rs `inject`), so that is the
                # layer a site is *reported* under when both refuse it
                "deciding_layer": 3 if l3 else (2 if l2 else None),
                "layer2_reason": LAYER2_REASON.get(inst["func"]) if l2 else None,
                "layer3_reason": (LAYER3_REASON["psi_observed"] if (l3 and writes)
                                  else (LAYER3_REASON["gpr_live"] if l3 else None)),
                "rev_ext_outcome": outcome,
            })

    by_forward: dict = {}
    for r in sites_out:
        b = by_forward.setdefault(r["forward_func"], {
            "n_sites": 0, "writes_psi": 0, "layer2_refusal": 0, "layer3_refusal": 0,
            "both": 0, "rev_ext_outcome": {}, "programs": []})
        b["n_sites"] += 1
        b["writes_psi"] += int(r["writes_psi"])
        b["layer2_refusal"] += int(r["layer2_refusal"])
        b["layer3_refusal"] += int(r["layer3_refusal"])
        b["both"] += int(r["layer2_refusal"] and r["layer3_refusal"])
        b["rev_ext_outcome"][r["rev_ext_outcome"]] = \
            b["rev_ext_outcome"].get(r["rev_ext_outcome"], 0) + 1
        if r["program"] not in b["programs"]:
            b["programs"].append(r["program"])

    # ------------------------------------------------------------------------------------
    # Layer 3, second mechanism: the *control-flow* question.
    #
    # The 14 sites above are the shipped `in_place` refusals, and for those the linear scan and
    # the reachability walk agree.  The refusals the walk *adds* are elsewhere: a site can pass
    # the linear scan and still have its resource read on the next iteration of its own loop.
    # They are recorded here, by name, so that the extension's totals are attributable rather
    # than merely smaller.
    # ------------------------------------------------------------------------------------
    loop_refusals = []
    for p in ext["programs"]:
        if p.get("status") != "measured" or not p.get("in_place"):
            continue
        name = p["program"]
        path = ROOT / p["source"].replace("\\", "/")
        if not path.exists():
            hits = M.resolve(name)
            if not hits:
                continue
            path = hits[0]
        mir_path = tmp / ("loop_" + name.replace(".", "_") + ".mir")
        _rep, emitted, err, _cmd = M.run_bennett(path, mir_path, True)
        if err is not None:
            continue
        original = M.strip_pass_artifacts(emitted)
        for idx, inst in enumerate(original):
            if not inst["dest"] or M.used_after(original, inst["dest"], idx):
                continue                      # not an eligible site (dest-last-use)
            writes = ((inst["op"] == "MWop")
                      or (inst["op"] == "MQop" and inst["func"] not in M.GPR_ONLY_QOP))
            if not linear_resource_is_dead_after(original, idx, inst["op"], inst["func"],
                                                 inst["dest"]):
                continue                      # already refused by the linear scan
            if M.resource_is_dead_after(original, idx, inst["op"], inst["func"],
                                        inst["dest"], True):
                continue                      # admitted by both
            lp = loop_of(original, idx)
            loop_refusals.append({
                "program": name, "source": p["source"], "mir_index": idx,
                "forward_op": inst["op"], "forward_func": inst["func"],
                "forward_imm": inst["imm"], "dest": inst["dest"], "src1": inst["src1"],
                "resource": "psi" if writes else inst["dest"],
                "back_edge": lp,
                "reachable_observers": reachable_observers(original, idx, writes,
                                                           inst["dest"]),
                "layer3_reason": (LAYER3_REASON["psi_observed_through_a_back_edge"] if writes
                                  else LAYER3_REASON["gpr_live_through_a_back_edge"]),
                "rev_ext_outcome": "in_place",
            })

    summary = {
        "shipped_in_place_sites": len(sites_out),
        "newly_realised_by_the_extension": sum(
            1 for r in sites_out if r["rev_ext_outcome"] == "injected"),
        "refused_at_layer2_only": sum(1 for r in sites_out
                                      if r["layer2_refusal"] and not r["layer3_refusal"]),
        "refused_at_layer3_only": sum(1 for r in sites_out
                                      if r["layer3_refusal"] and not r["layer2_refusal"]),
        "refused_at_both_layers": sum(1 for r in sites_out
                                      if r["layer2_refusal"] and r["layer3_refusal"]),
        "sites_refused_by_loop_aware_liveness": len(loop_refusals),
        "sites_whose_confinement_refusal_was_mis_attributed": sum(
            1 for r in sites_out if not r["writes_psi"]),
        "by_forward": by_forward,
        "rev_ext_partition": {
            "injected": ext["summary"]["injected_total"],
            "unencodable": ext["summary"]["unencodable_total"],
            "in_place": ext["summary"]["in_place_total"],
            "skipped": ext["summary"]["skipped_total"],
        },
        "shipped_partition": {
            "injected": pinned["summary"]["injected_total"],
            "unencodable": pinned["summary"]["unencodable_total"],
            "in_place": pinned["summary"]["in_place_total"],
            "skipped": pinned["summary"]["skipped_total"],
        },
    }
    out = {
        "schema": "weave_summer.bennett.rev_ext_site_attribution/v1",
        "question": ("Of the 14 shipped in-place refusals, how many does the extension "
                     "realise, and at which of the three layers is each one refused?"),
        "layers": {
            "1_encoding": "does an inverse opcode exist?  (inverse_lir_gated, row exists)",
            "2_reversibility": ("does the inverse FUNCTION exist from the state the forward "
                                "leaves?  (inverse_lir_gated returns None at this site's own "
                                "operand shape)"),
            "3_observability": ("is the resource the forward modified dead afterwards?  "
                                "(resource_is_dead_after, asked over the MIR control-flow graph "
                                "-- a read on a later iteration through a back edge counts)"),
        },
        "summary": summary,
        "sites": sites_out,
        # The layer-3 refusals the reachability walk *adds*, which the 14 above do not cover:
        # a site can pass the linear scan and still have its resource read on the next iteration
        # of its own loop.  Without this list the extension's smaller `injected` and larger
        # `in_place` would be unattributable.
        "loop_aware_liveness": {
            "rule": ("a site is ineligible when the resource it wrote is observed on ANY path "
                     "from the site, back edges included (BennettPass::reachable_after).  Plain "
                     "reachability, not a kill-aware dataflow: it never asks whether a path "
                     "re-defines the resource before reading it, so it can refuse a site a "
                     "kill-aware analysis would admit -- the error is always towards refusal"),
            "recorded_by": "qslc/tests/isa_gap_probe/t5_loop_liveness.py",
            "sites": loop_refusals,
        },
    }
    (PAPER / "REV_EXT_SITE_ATTRIBUTION.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print("=" * 100)
    print("  The 14 shipped in-place refusals, re-evaluated against the extension")
    print("=" * 100)
    print("%-26s %-5s %-6s %-6s %-4s %-4s %-4s %s"
          % ("program", "idx", "fwd", "imm", "psi", "L2", "L3", "outcome under rev-ext"))
    print("-" * 100)
    for r in sites_out:
        print("%-26s %-5d %-6s %-6s %-4s %-4s %-4s %s"
              % (r["program"], r["mir_index"], r["forward_func"], r["forward_imm"],
                 r["writes_psi"], r["layer2_refusal"], r["layer3_refusal"],
                 r["rev_ext_outcome"]))
    print()
    print("  layer-3 refusals added by the loop-aware (control-flow) question: %d"
          % len(loop_refusals))
    for r in loop_refusals:
        print("    %-24s idx %-3d %-8s %-6s dest=%-5s resource=%-5s back edge %s -> idx %d"
              % (r["program"], r["mir_index"], r["forward_op"], r["forward_func"], r["dest"],
                 r["resource"], r["back_edge"]["target"], r["back_edge"]["tail"]))
        for o in r["reachable_observers"]:
            print("        observed by idx %-3d %-6s %-6s (%s)"
                  % (o["index"], o["op"], o["func"] or "-", o["kind"]))
    print()
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:2200])
    print()
    print("wrote", PAPER / "REV_EXT_SITE_ATTRIBUTION.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
