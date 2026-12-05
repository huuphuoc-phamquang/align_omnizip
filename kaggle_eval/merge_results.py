"""Gộp các file shard của mỗi method thành một file (mỗi qid một dòng, ưu tiên bản không lỗi)."""
import json, os, sys
import pandas as pd
import svb_eval as E

cfg = json.load(open(sys.argv[1], encoding="utf-8"))          # đường dẫn config, vd ../configs/ws_mmr.json
methods = sys.argv[2:]                                          # để trống = mọi method có kết quả
out_dir = os.path.join(cfg["results_dir"], "merged")            # thư mục riêng, không lẫn với file worker dùng để resume
os.makedirs(out_dir, exist_ok=True)

recs = E.load_records(cfg["result_roots"], cfg["run_tag"])
for m in methods or sorted({r["method"] for r in recs}):
    rows = sorted((r for r in recs if r["method"] == m), key=lambda r: r["idx"])
    with open(os.path.join(out_dir, f"{m}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{m}.csv"), index=False, encoding="utf-8-sig")
    print(f"{m}: {len(rows)} câu, lỗi {sum(bool(r['error']) for r in rows)}, "
          f"accuracy {sum(r['correct'] for r in rows) / max(len(rows), 1):.4f} -> {out_dir}/{m}.jsonl")
