"""Index compact v2 clips by visible motion using the full-mask scene sweep."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

def build(shards, out):
    groups = defaultdict(list)
    seen = set()
    counts = Counter()
    for path in sorted(shards.glob("*.csv")):
        with path.open(newline="") as source:
            for r in csv.DictReader(source):
                if r["k"] != "1":
                    continue
                split, parent, assigned = (r[k] for k in ("split", "parent", "condition"))
                key = split, parent, assigned
                visible, frames = int(r["visible_frames"]), int(r["frames"])
                if key in seen or not 0 <= visible <= frames:
                    raise ValueError(key)
                seen.add(key)
                label = "stationary" if visible == 0 and assigned in ("translating", "rotating") else assigned
                groups[split, label].append(dict(split=split,parent=parent,scene_label=label,
                    simulated_condition=assigned,visible_frames=visible,frames=frames,
                    shard=f"{split}/{path.stem}.tar",rgb_prefix=f"{parent}/{assigned}/",
                    fields_member=f"{parent}/cond_{assigned}.npz"))
                counts[split,assigned,label] += 1
    if len(seen) != 26800 or len({(s,p) for s,p,_ in seen}) != 11700:
        raise ValueError("Incomplete compact v2 release")
    for (split,label), rows in groups.items():
        folder=out/split
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/f"{label}.csv").open("w",newline="") as stream:
            w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
    with (out/"counts.csv").open("w",newline="") as stream:
        w=csv.writer(stream);w.writerow(["split","simulated_condition","scene_label","clips"])
        w.writerows([*key,n] for key,n in sorted(counts.items()))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args();build(args.shards,args.out)
