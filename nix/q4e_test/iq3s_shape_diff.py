#!/usr/bin/env python3
"""nix/q4e_test/iq3s_shape_diff.py (15 Dec 2026, M2c — docs/IQ3_S_Q4E_PLAN.md): the GSQ/RCO shape
audit's comparison. Two iq3s_tsv.cpp censuses (name, type, ne0..ne2, row_bytes, nbytes per tensor)
in, the audit's questions out: do the two models' shards carry the same names and shapes (RCO only
re-types), which tensors were re-typed (the bit allocation), and where do ISTA's low-bit expert
tensors sit. Usage: iq3s_shape_diff.py ista.tsv unsloth.tsv"""
import re
import sys
from collections import Counter

NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS",
         17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
         29: "IQ1_M", 30: "BF16"}


def load(path):
    d = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        d[f[0]] = (int(f[1]), (int(f[2]), int(f[3]), int(f[4])), int(f[5]), int(f[6]))
    return d


def family(name):
    name = re.sub(r"^blk\.\d+\.", "", name)
    return re.sub(r"\.\d+\.", ".N.", name)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.splitlines()[0] + "\nusage: iq3s_shape_diff.py ista.tsv unsloth.tsv")
    a, b = load(sys.argv[1]), load(sys.argv[2])   # a = ISTA's IQ3_S, b = the reference (Unsloth)
    only_a, only_b = set(a) - set(b), set(b) - set(a)
    print("names only in %s: %s" % (sys.argv[1], sorted(only_a) or "none"))
    print("names only in %s: %s" % (sys.argv[2], sorted(only_b) or "none"))
    dim = [n for n in a if n in b and a[n][1] != b[n][1]]
    print("dim mismatches: %d" % len(dim))
    for n in dim[:10]:
        print("  ", n, a[n][1], b[n][1])
    rb = [n for n in a if n in b and a[n][2] != b[n][2]]
    print("row_bytes mismatches: %d (the re-typed tensors, minus same-size type pairs)" % len(rb))
    tdiff = {n: (a[n][0], b[n][0]) for n in a if n in b and a[n][0] != b[n][0]}
    print("\ntensors re-typed: %d of %d" % (len(tdiff), len(a)))
    print("type pairs (first, second) counts: %s"
          % dict(sorted(Counter(tdiff.values()).items())))
    print("\ntype map by family (first model):")
    fams = {}
    for n, (t, _, _, _) in a.items():
        fams.setdefault(family(n), Counter())[NAMES.get(t, str(t))] += 1
    for f in sorted(fams):
        print("  %s: %s" % (f, dict(fams[f])))
    print("\nlow-bit expert tensors (type < 21, ffn_*_exps):")
    for n in sorted(a, key=lambda s: (len(s), s)):
        t = a[n][0]
        if t in (16, 17, 18, 21, 22, 29) and "_exps" in n:
            m = re.match(r"blk\.(\d+)\.", n)
            print("  blk.%2s %-28s %s" % (m.group(1), n.split(".", 2)[2], NAMES[t]))


if __name__ == "__main__":
    main()