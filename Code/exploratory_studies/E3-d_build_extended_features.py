#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-d: build extended candidate-level features for alternative window pairs.

Reuses the validated E1-f builder for each pair. Only the source window and
non-target cross-windows are used for extended features; the target-window
cube is never read. Temporal features use strictly earlier days t-k within the
same base year.

Default pairs:
  w35 -> w70, w70 -> w120, w35 -> w120, w70 -> w180

Outputs:
  E3-d_features_extended/ws{source}_wt{target}/
    edge_features_extended_only_persistence_...
    manifest_extended_persistence_...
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
    parser = argparse.ArgumentParser(description="E3-d build extended features for pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--windows", default="35,70,120,180")
    parser.add_argument("--allowed-windows", default=None)
    parser.add_argument("--baseline-feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-d_features_extended_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--iqd-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--years", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "E1-f_build_extended_features.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E1-f builder: {script}")
    all_windows = [int(x) for x in str(args.windows).split(",") if x.strip()]
    allowed = (
        [int(x) for x in str(args.allowed_windows).split(",") if x.strip()]
        if args.allowed_windows else None
    )
    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in parse_pairs(args.pairs):
        token = f"ws{ws}_wt{wt}"
        base_dir = os.path.join(args.baseline_feature_root, token)
        pair_out = os.path.join(args.output_dir, token)
        if not os.path.isdir(base_dir):
            raise SystemExit(f"Missing baseline feature directory for {token}: {base_dir}")
        os.makedirs(pair_out, exist_ok=True)
        if allowed is None:
            # Same rule as E3-a: a window longer than the target holds target
            # information, so it is never used as a cross window.
            windows_arg = sorted({w for w in all_windows if w < wt} | {ws, wt})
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
            "--baseline-feature-dir", base_dir,
            "--output-dir", pair_out,
            "--q", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--horizon", "0",
            "--windows", ",".join(str(w) for w in windows_arg),
        ]
        if args.years:
            cmd += ["--years", args.years]
        if args.overwrite:
            cmd += ["--overwrite"]
        print(f"\n=== E3-d building extended features {token} (windows={windows_arg}) ===")
        subprocess.run(cmd, check=True)
    print("\nE3-d complete.")


if __name__ == "__main__":
    main()
