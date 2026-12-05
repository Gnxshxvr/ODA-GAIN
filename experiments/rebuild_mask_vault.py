"""Rebuild / verify the frozen MaskVault (repair E6).

Authoritative source of truth: the `mask_sha256` recorded in every frozen per-run
result artifact. The vault must agree with those hashes for all
7 sites x 4 scenarios x 5 seeds = 140 mask files.

Usage
-----
    python experiments/rebuild_mask_vault.py --verify      # verify only (default)
    python experiments/rebuild_mask_vault.py --rebuild     # regenerate any file that
                                                          # disagrees with the artifacts

Exit code is non-zero if any file is missing, corrupt, or disagrees with the runs.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.masking.vault import MaskVault, MaskVaultIntegrityError  # noqa: E402

VAULT_DIR = "data_cache/masks"


def authoritative_hashes():
    """(site, scenario, seed) -> (mask_sha256, n_windows), read from the run artifacts."""
    auth = {}
    conflict = defaultdict(set)
    for pat in ("results/experiments/*.json", "results/baselines/*.json"):
        for f in sorted(glob.glob(pat)):
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            site, scen = d.get("site"), d.get("scenario")
            seed = d.get("seed_idx", d.get("seed"))
            h = d.get("mask_sha256")
            if not (site and scen and seed and h):
                continue
            nw = d.get("test_metrics", {}).get("n_test_windows") or d.get("n_test_windows")
            if nw is None:
                continue
            conflict[(site, scen, seed)].add(h)
            auth[(site, scen, seed)] = (h, int(nw))
    multi = {k: v for k, v in conflict.items() if len(v) > 1}
    if multi:
        raise SystemExit(f"FATAL: run artifacts disagree on mask hashes: {list(multi)[:5]}")
    return auth


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="regenerate files that disagree with the frozen run artifacts")
    ap.add_argument("--verify", action="store_true",
                    help="verify only (default behaviour)")
    args = ap.parse_args()

    auth = authoritative_hashes()
    print(f"authoritative (site, scenario, seed) keys from run artifacts: {len(auth)}")

    vault = MaskVault(vault_dir=VAULT_DIR)
    ok = bad = missing = 0
    problems = []

    for (site, scen, seed), (want_hash, nw) in sorted(auth.items()):
        path = os.path.join(VAULT_DIR, f"{site}_{scen}_seed{seed}.npz")
        if not os.path.exists(path):
            missing += 1
            problems.append((site, scen, seed, "MISSING", "-", want_hash[:12]))
            if args.rebuild:
                vault.get_test_masks(site, scen, seed, nw, allow_regenerate=True)
            continue
        try:
            with np.load(path) as z:
                M = np.array(z["M_batch"])
                got = str(z["mask_sha256"])
        except Exception as exc:  # corrupt file
            bad += 1
            problems.append((site, scen, seed, f"UNREADABLE ({exc})", "-", want_hash[:12]))
            continue

        recomputed = hashlib.sha256(M.tobytes()).hexdigest()
        if M.shape != (nw, 336, 7) or got != recomputed or got != want_hash:
            bad += 1
            problems.append((site, scen, seed, "MISMATCH",
                             f"shape={M.shape} hash={got[:12]}", f"n={nw} hash={want_hash[:12]}"))
            if args.rebuild:
                vault.get_test_masks(site, scen, seed, nw, allow_regenerate=True)
        else:
            ok += 1

    print(f"\nVERIFIED OK : {ok}")
    print(f"MISMATCHED  : {bad}")
    print(f"MISSING     : {missing}")
    print(f"TOTAL       : {ok + bad + missing} / {len(auth)}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  {p[0]:<8} {p[1]} seed{p[2]}  {p[3]:<22} found: {p[4]:<34} want: {p[5]}")

    if args.rebuild and (bad or missing):
        print("\nRebuilt. Re-run with --verify to confirm.")
        return 1
    return 0 if (bad == 0 and missing == 0 and ok == len(auth)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
