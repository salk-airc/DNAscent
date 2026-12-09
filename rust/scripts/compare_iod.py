"""Compare a C++ and a Rust DNAscent meIODy run (output .IOD file plus captured stdout/stderr).

Question: does the Rust meIODy produce the same output as the C++ one?

Quantities (printed as JSON):
  iod_identical     cmp of the two .IOD files after dropping the #SystemStartTime and #Software lines
                    (wall-clock time and binary path differ by construction).
  sections[name]    per section (">Name:" blocks and the "#" header block):
                      identical       lines equal in order
                      sorted_equal    sorted(lines_cpp) == sorted(lines_rs)  (same multiset; the C++ appends
                                      OpenMP results in completion order, so Sim* sections only match in order at -t 1)
                      n_cpp, n_rs     line counts
                      max_abs_diff    max_i |x_cpp[i] - x_rs[i]| over numeric fields of equal-length sections
                      n_diff          count of numeric fields with x_cpp[i] != x_rs[i]
  stdout_identical, stderr_identical  equality of captured streams, after dropping lines the C++ bundle's
                    loader and TensorFlow print (lines containing "tensorflow" or starting with a path and "Relink").

Command: python3 compare_iod.py <cpp.IOD> <rs.IOD> [<cpp.out> <rs.out> <cpp.err> <rs.err>]
"""
import json
import sys


def sections(path):
    out, name = {"#header": []}, "#header"
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("#SystemStartTime") or line.startswith("#Software"):
            continue
        if line.startswith(">"):
            name = line
            out[name] = []
        else:
            out[name].append(line)
    return out


def nums(lines):
    v = []
    for l in lines:
        for f in l.replace("\t", " ").split(" "):
            try:
                v.append(float(f))
            except ValueError:
                pass
    return v


def stream(path):
    return [l for l in open(path) if "tensorflow" not in l and "Relink `" not in l]


def main():
    a, b = sections(sys.argv[1]), sections(sys.argv[2])
    res = {"iod_identical": a == b, "sections": {}}
    for k in list(dict.fromkeys(list(a) + list(b))):
        x, y = a.get(k, []), b.get(k, [])
        s = {"identical": x == y, "sorted_equal": sorted(x) == sorted(y), "n_cpp": len(x), "n_rs": len(y)}
        nx, ny = nums(x), nums(y)
        if len(nx) == len(ny):
            d = [abs(p - q) for p, q in zip(nx, ny)]
            s["max_abs_diff"] = max(d, default=0.0)
            s["n_diff"] = sum(1 for p, q in zip(nx, ny) if p != q)
        res["sections"][k] = s
    if len(sys.argv) == 7:
        res["stdout_identical"] = stream(sys.argv[3]) == stream(sys.argv[4])
        res["stderr_identical"] = stream(sys.argv[5]) == stream(sys.argv[6])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
