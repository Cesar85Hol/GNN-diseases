#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import Counter
import torch


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def sample_id_from_path(p: str) -> str:
    """
    Example:
      /path/to/abc123_lioness.parquet -> abc123
    """
    name = Path(p).name
    if name.endswith("_lioness.parquet"):
        return name.replace("_lioness.parquet", "")
    return Path(name).stem


def count_labels(sample_ids, labels_map):
    cnt = Counter()
    missing = []
    for sid in sample_ids:
        if sid not in labels_map:
            missing.append(sid)
        else:
            cnt[labels_map[sid]] += 1
    return cnt, missing


def print_counter(title, cnt):
    print(f"{title}:")
    if not cnt:
        print("  <empty>")
        return
    for k in sorted(cnt.keys()):
        print(f"  class {k}: {cnt[k]}")


def main():
    ap = argparse.ArgumentParser(description="Verify fold/meta/labels/checkpoint alignment.")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint")
    ap.add_argument("--labels_json", type=str, required=True, help="Path to labels json")
    ap.add_argument("--fold_meta_json", type=str, required=True, help="Path to fold meta json")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    labels_path = Path(args.labels_json)
    meta_path = Path(args.fold_meta_json)

    print("=== LOAD FILES ===")
    meta = load_json(meta_path)
    labels_map = load_json(labels_path)

    print(f"meta file:   {meta_path}")
    print(f"labels file: {labels_path}")
    print(f"ckpt file:   {ckpt_path}")
    print()

    print("=== META BASIC INFO ===")
    print("fold_id:", meta.get("fold_id"))
    print("meta checkpoint:", meta.get("checkpoint"))
    print("model_class:", meta.get("model_class"))
    print("model_kwargs:", meta.get("model_kwargs"))
    print("metrics:", meta.get("metrics"))
    print()

    # compare checkpoint basename
    meta_ckpt = meta.get("checkpoint")
    if meta_ckpt is not None:
        same_basename = Path(meta_ckpt).name == ckpt_path.name
        print("=== CHECKPOINT PATH CONSISTENCY ===")
        print("meta checkpoint basename:", Path(meta_ckpt).name)
        print("provided ckpt basename:  ", ckpt_path.name)
        print("basename match:", same_basename)
        print()

    # extract IDs from train/test files
    train_files = meta.get("train_files", [])
    test_files = meta.get("test_files", [])

    train_ids_from_files = [sample_id_from_path(p) for p in train_files]
    test_ids_from_files = [sample_id_from_path(p) for p in test_files]

    # explicit sample_ids if present
    train_ids_meta = meta.get("train_sample_ids", None)
    test_ids_meta = meta.get("test_sample_ids", None)

    print("=== TRAIN/TEST COUNTS FROM META ===")
    print("n_train_files:", len(train_files))
    print("n_test_files: ", len(test_files))
    print("n_train_ids_from_files:", len(train_ids_from_files))
    print("n_test_ids_from_files: ", len(test_ids_from_files))
    if train_ids_meta is not None:
        print("n_train_sample_ids:", len(train_ids_meta))
    if test_ids_meta is not None:
        print("n_test_sample_ids: ", len(test_ids_meta))
    print()

    # compare extracted IDs vs explicit IDs
    if train_ids_meta is not None:
        print("=== TRAIN IDS CONSISTENCY ===")
        set_a = set(train_ids_from_files)
        set_b = set(train_ids_meta)
        print("match:", set_a == set_b)
        print("only_in_train_files_ids:", len(set_a - set_b))
        print("only_in_train_sample_ids:", len(set_b - set_a))
        if set_a - set_b:
            print("example only_in_train_files_ids:", list(sorted(set_a - set_b))[:10])
        if set_b - set_a:
            print("example only_in_train_sample_ids:", list(sorted(set_b - set_a))[:10])
        print()

    if test_ids_meta is not None:
        print("=== TEST IDS CONSISTENCY ===")
        set_a = set(test_ids_from_files)
        set_b = set(test_ids_meta)
        print("match:", set_a == set_b)
        print("only_in_test_files_ids:", len(set_a - set_b))
        print("only_in_test_sample_ids:", len(set_b - set_a))
        if set_a - set_b:
            print("example only_in_test_files_ids:", list(sorted(set_a - set_b))[:10])
        if set_b - set_a:
            print("example only_in_test_sample_ids:", list(sorted(set_b - set_a))[:10])
        print()

    # use explicit ids if available, otherwise fallback to file-derived ids
    train_ids = train_ids_meta if train_ids_meta is not None else train_ids_from_files
    test_ids = test_ids_meta if test_ids_meta is not None else test_ids_from_files

    train_set = set(train_ids)
    test_set = set(test_ids)

    print("=== TRAIN/TEST SET SANITY CHECKS ===")
    overlap = train_set & test_set
    print("train unique:", len(train_set))
    print("test unique: ", len(test_set))
    print("overlap train/test:", len(overlap))
    if overlap:
        print("example overlap:", list(sorted(overlap))[:10])
    print()

    print("=== GLOBAL LABEL DISTRIBUTION ===")
    global_cnt = Counter(labels_map.values())
    print_counter("labels_json counts", global_cnt)
    print()

    print("=== LABEL DISTRIBUTION ON TRAIN/TEST SPLITS ===")
    train_cnt, train_missing = count_labels(train_ids, labels_map)
    test_cnt, test_missing = count_labels(test_ids, labels_map)

    print_counter("train label counts", train_cnt)
    print_counter("test label counts", test_cnt)
    print()

    print("missing train ids in labels:", len(train_missing))
    if train_missing:
        print("example missing train ids:", train_missing[:10])

    print("missing test ids in labels:", len(test_missing))
    if test_missing:
        print("example missing test ids:", test_missing[:10])
    print()

    # checkpoint inspection
    print("=== CHECKPOINT INSPECTION ===")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            print("checkpoint top-level keys:", list(ckpt.keys())[:50])

            # common training checkpoint fields
            for k in [
                "model_state_dict",
                "state_dict",
                "optimizer_state_dict",
                "epoch",
                "best_epoch",
                "fold_id",
                "config",
                "metrics",
                "train_ids",
                "test_ids",
                "train_files",
                "test_files",
            ]:
                if k in ckpt:
                    v = ckpt[k]
                    if isinstance(v, (list, tuple)):
                        print(f"{k}: list len={len(v)}")
                    elif isinstance(v, dict):
                        print(f"{k}: dict keys={list(v.keys())[:20]}")
                    else:
                        print(f"{k}: {v}")
        else:
            print("checkpoint is not a dict; type:", type(ckpt))
    except Exception as e:
        print("ERROR loading checkpoint:", repr(e))
    print()

    print("=== QUICK INTERPRETATION ===")
    print("- If test label counts look reasonable and match the fold size, the meta/labels link is probably fine.")
    print("- If many test ids are missing in labels, your labels_json is not aligned with the fold.")
    print("- If overlap train/test > 0, the split metadata is inconsistent.")
    print("- If checkpoint basename does not match meta checkpoint basename, you may be explaining the wrong .pt.")
    print("- If all of the above looks correct, the next step is to run inference ONLY on test_ids and print the confusion matrix.")


if __name__ == "__main__":
    main()