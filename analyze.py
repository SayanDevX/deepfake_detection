"""
analyze.py
----------
Runs deepfake detection on all face images extracted by extractor.py.

Usage:
    python analyze.py                        # analyze 'aligned faces/' folder
    python analyze.py --dir "my_faces"       # specify custom folder
    python analyze.py --sample 50            # analyze a random sample of 50 faces
"""

import os
import sys
import time
import argparse
import random

# Force UTF-8 output on Windows to handle special characters
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---- Parse args ----
parser = argparse.ArgumentParser()
parser.add_argument("--dir",    default="aligned faces",
                    help="Folder containing extracted face images")
parser.add_argument("--sample", type=int, default=0,
                    help="Random sample N faces (0 = all)")
args = parser.parse_args()

FACE_DIR = args.dir

# ---- Collect images ----
all_files = sorted([
    os.path.join(FACE_DIR, f)
    for f in os.listdir(FACE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if not all_files:
    print(f"No face images found in '{FACE_DIR}'. Run extractor.py first.")
    sys.exit(1)

if args.sample > 0 and args.sample < len(all_files):
    all_files = random.sample(all_files, args.sample)
    all_files.sort()
    print(f"Analyzing random sample of {len(all_files)} faces from '{FACE_DIR}'")
else:
    print(f"Analyzing {len(all_files)} face images from '{FACE_DIR}'")

# ---- Load detector ----
from deepfake_detector import predict_batch

print()
print("Running inference...")
t0      = time.time()
results = predict_batch(all_files, batch_size=32)
elapsed = time.time() - t0

# ---- Per-frame table ----
print()
print(f"{'#':<6} {'File':<22} {'REAL %':>8} {'FAKE %':>8}  Verdict")
print("-" * 58)

FAKE_THRESHOLD = 0.5
fake_count  = 0
real_count  = 0
fake_scores = []

for i, r in enumerate(results):
    fname    = os.path.basename(r["path"])
    real_pct = r["real"] * 100
    fake_pct = r["fake"] * 100
    verdict  = "[FAKE]" if r["fake"] >= FAKE_THRESHOLD else "[REAL]"
    fake_scores.append(r["fake"])

    if r["fake"] >= FAKE_THRESHOLD:
        fake_count += 1
    else:
        real_count += 1

    print(f"{i+1:<6} {fname:<22} {real_pct:>7.1f}% {fake_pct:>7.1f}%  {verdict}")

# ---- Aggregate summary ----
total    = len(results)
avg_fake = sum(fake_scores) / total * 100
avg_real = 100 - avg_fake

fake_pct_total = fake_count / total * 100
real_pct_total = real_count / total * 100

print()
print("=" * 58)
print(f"  Total frames analyzed : {total}")
print(f"  Flagged as REAL       : {real_count:>4}  ({real_pct_total:.1f}%)")
print(f"  Flagged as FAKE       : {fake_count:>4}  ({fake_pct_total:.1f}%)")
print()
print(f"  Avg REAL confidence   : {avg_real:.1f}%")
print(f"  Avg FAKE confidence   : {avg_fake:.1f}%")
print()

# Final verdict banner
if avg_fake >= 70:
    verdict_str = f"DEEPFAKE  ({avg_fake:.1f}% confidence)"
    banner      = "!!! LIKELY DEEPFAKE !!!"
elif avg_fake >= 50:
    verdict_str = f"LIKELY DEEPFAKE  ({avg_fake:.1f}% confidence)"
    banner      = "!  PROBABLY DEEPFAKE  !"
elif avg_fake >= 30:
    verdict_str = f"UNCERTAIN  (FAKE {avg_fake:.1f}% / REAL {avg_real:.1f}%)"
    banner      = "?  INCONCLUSIVE  ?"
else:
    verdict_str = f"REAL  ({avg_real:.1f}% confidence)"
    banner      = "*** LIKELY REAL ***"

print(f"  FINAL VERDICT: {banner}")
print(f"  {verdict_str}")
print("=" * 58)
print(f"\n  Inference time: {elapsed:.2f}s for {total} images ({total/elapsed:.1f} img/s)")