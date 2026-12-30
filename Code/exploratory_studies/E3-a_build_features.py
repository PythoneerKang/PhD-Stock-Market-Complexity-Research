#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-a: build feature tables for alternative source->target window pairs.

This is a thin parameterized wrapper around the validated E1-a feature builder
so that E3 uses the identical candidate, label, and leakage logic as E1.

Default window pairs:
  w35 -> w70
  w70 -> w120
  w35 -> w120
  w70 -> w180

Leakage rule (default, consistent with E1):
  the target window is always excluded from predictors; features may use the
  source window, other same-day non-target windows, and market controls.
  Use --allowed-windows to restrict the non-target windows further.

Outputs:
  E3-a_features/ws{source}_wt{target}/edge_features_persistence_...csv
  E3-a_features/ws{source}_wt{target}/manifest_persistence_...json
"""

import argparse
import os
import subprocess
import sys


def parse_pairs(text):
    pairs = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.replace("->", ":").replace(">", ":").split(":")
        if len(parts) != 2:
            raise SystemExit(f"Invalid pair '{item}'; expected SOURCE:TARGET")
        ws, wt = int(parts[0].lstrip("w")), int(parts[1].lstrip("w"))
        if ws == wt:
            raise SystemExit(f"source and target must differ: {item}")
        pairs.append((ws, wt))
    if not pairs:
        raise SystemExit("No window pairs supplied.")
    return pairs


def main():
    parser = argparse.ArgumentParser(description="E3-a build features for window pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--windows", default="35,70,120,180",
                        help="All same-day windows available to the builder")
    parser.add_argument("--allowed-windows", default=None,
                        help="Optional comma list restricting non-target windows "
                             "used for features; default is all non-target windows")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--iqd-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--years", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    pairs = parse_pairs(args.pairs)
    all_windows = [int(x) for x in str(args.windows).split(",") if x.strip()]
    allowed = (
        [int(x) for x in str(args.allowed_windows).split(",") if x.strip()]
        if args.allowed_windows else None
    )
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "E1-a_build_features.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E1-a builder: {script}")

    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in pairs:
        token = f"ws{ws}_wt{wt}"
        pair_out = os.path.join(args.output_dir, token)
        os.makedirs(pair_out, exist_ok=True)
        if allowed is None:
            # Default to the allowed-window rule: extra non-target windows must
            # be shorter than the target window, and the source window is kept.
            extras = [w for w in all_windows if w < wt and w not in (ws, wt)]
            windows_arg = sorted(set(extras + [ws, wt]))
        else:
            if wt in allowed:
                raise SystemExit(
                    f"Pair {token}: target window w{wt} cannot be in --allowed-windows."
                )
            windows_arg = sorted(set(allowed + [ws, wt]))
        cmd = [
            sys.executable, script,
            "--surg-dir", args.surg_dir,
            "--orc-dir", args.orc_dir,
            "--tda-dir", args.tda_dir,
            "--iqd-dir", args.iqd_dir,
            "--data-dir", args.data_dir,
            "--raw-dir", args.raw_dir,
            "--output-dir", pair_out,
            "--qs", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--windows", ",".join(str(w) for w in windows_arg),
            "--task", "persistence",
        ]
        if args.years:
            cmd += ["--years", args.years]
        if args.overwrite:
            cmd += ["--overwrite"]
        print(f"\n=== E3-a building {token} (windows={windows_arg}) ===")
        subprocess.run(cmd, check=True)
    print("\nE3-a complete.")


if __name__ == "__main__":
    main()
