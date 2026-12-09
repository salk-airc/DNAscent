"""Compare C++ and Rust forkSense outputs for every test case.

Question: do the Rust and C++ forkSense runs write the same files, stderr and exit code?
For each case dir <root>/<case>/{cpp,rs} and each output file (out.forkSense and the 8 beds):
  identical = (file bytes equal after dropping the #SystemStartTime and #Software header lines)
  sorted_identical = (multiset of records equal), a record being one bed line, or one read block
    (">" header plus its rows) of out.forkSense; used for -t 16, where the C++ writes reads in thread
    completion order
  header_identical = (header lines other than #SystemStartTime and #Software equal)
Also stderr_identical (bytes equal), rc_cpp, rc_rs, ms_cpp, ms_rs (wall ms from the runner).
Command: python3 compare_forksense.py ~/dnascent-port/forksense > forksense_compare.json
"""
import json, os, sys

FILES = ["out.forkSense", "terminations_DNAscent_forkSense.bed", "origins_DNAscent_forkSense.bed",
         "leftForks_DNAscent_forkSense.bed", "rightForks_DNAscent_forkSense.bed",
         "leftForks_DNAscent_forkSense_stressSignatures.bed", "rightForks_DNAscent_forkSense_stressSignatures.bed",
         "BrdU_DNAscent_forkSense.bed", "EdU_DNAscent_forkSense.bed"]
SKIP = ("#SystemStartTime", "#Software")


def load(p):
    head, body = [], []
    with open(p) as f:
        for line in f:
            if line.startswith("#"):
                if not line.startswith(SKIP):
                    head.append(line)
            else:
                body.append(line)
    return head, body


def records(body, main):
    if not main:
        return sorted(body)
    blocks = []
    for line in body:
        if line.startswith(">"):
            blocks.append(line)
        else:
            blocks[-1] += line
    return sorted(blocks)


def read(p):
    return open(p).read().strip() if os.path.exists(p) else None


root = sys.argv[1]
out = {}
for case in sorted(os.listdir(root)):
    c, r = os.path.join(root, case, "cpp"), os.path.join(root, case, "rs")
    if not os.path.isdir(c):
        continue
    res = {"rc_cpp": read(c + "/rc"), "rc_rs": read(r + "/rc"), "ms_cpp": read(c + "/ms"), "ms_rs": read(r + "/ms"),
           "stderr_identical": read(c + "/stderr") == read(r + "/stderr"), "files": {}}
    for fn in FILES:
        if not os.path.exists(os.path.join(c, fn)):
            res["files"][fn] = "missing_cpp" + ("" if os.path.exists(os.path.join(r, fn)) else "_and_rs")
            continue
        if not os.path.exists(os.path.join(r, fn)):
            res["files"][fn] = "missing_rs"
            continue
        hc, bc = load(os.path.join(c, fn))
        hr, br = load(os.path.join(r, fn))
        rc_, rr = records(bc, fn == "out.forkSense"), records(br, fn == "out.forkSense")
        res["files"][fn] = {"header_identical": hc == hr, "identical": hc == hr and bc == br,
                            "sorted_identical": rc_ == rr, "records_cpp": len(rc_), "records_rs": len(rr),
                            "records_only_cpp": len(set(rc_) - set(rr)), "records_only_rs": len(set(rr) - set(rc_))}
    out[case] = res
json.dump(out, sys.stdout, indent=1)
