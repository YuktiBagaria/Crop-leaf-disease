"""
Reads bench_results/*_result.json (written by train_mobilenetv3.py /
train_resnet50.py) plus the optional bench_results/custom_cnn_reference.json
(a lookup you point at the confirmed CNN checkpoint -- this script never
trains or evaluates anything itself) and prints the comparison table for
REVIEWER_CHANGES.md items 2/3: params, train time/epoch, test accuracy,
inference time/image, plus params-vs-accuracy scatter data.

No TensorFlow dependency -- pure stdlib + optional matplotlib for the
scatter plot.
"""
import json
import os

REPO = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(REPO, "bench_results")

ROWS = [
    ("Our CNN", "custom_cnn_reference"),
    ("MobileNetV3Small", "mobilenetv3"),
    ("ResNet50", "resnet50"),
]


def load(name):
    # custom_cnn_reference.json is a plain lookup file (per the approved
    # benchmark plan) and deliberately has no "_result" suffix, unlike the
    # trained-model result files -- handle it explicitly rather than via
    # the shared f"{name}_result.json" pattern.
    if name == "custom_cnn_reference":
        path = os.path.join(RESULTS_DIR, "custom_cnn_reference.json")
    else:
        path = os.path.join(RESULTS_DIR, f"{name}_result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(v, spec="{:.2f}"):
    return spec.format(v) if v is not None else "TBD"


def main():
    print(f"{'Model':<20} {'Params':>12} {'Train s/epoch':>14} {'Test Acc':>10} {'Inference ms/img':>18}")
    print("-" * 78)
    scatter = []
    for label, key in ROWS:
        r = load(key)
        if r is None:
            print(f"{label:<20} {'TBD':>12} {'TBD':>14} {'TBD':>10} {'TBD':>18}")
            continue
        params = r.get("params_total") or r.get("params")
        epoch_time = r.get("avg_epoch_time_s")
        acc = r.get("test_accuracy")
        lat = r.get("inference_latency", {})
        lat_ms = lat.get("mean_ms") if isinstance(lat, dict) else r.get("inference_ms_per_image")

        print(f"{label:<20} {params:>12,} {fmt(epoch_time):>14} "
              f"{fmt(acc*100 if acc is not None else None) + '%':>10} {fmt(lat_ms):>18}")
        if params is not None and acc is not None:
            scatter.append((label, params, acc * 100))

    print()
    print("Params-vs-accuracy scatter data (for item 3's plot):")
    for label, params, acc_pct in scatter:
        print(f"  {label}: params={params:,}  test_accuracy={acc_pct:.2f}%")

    if len(scatter) < len(ROWS):
        missing = [label for label, key in ROWS if load(key) is None]
        print()
        print(f"Missing rows (not yet run / not yet pointed at a reference): {missing}")


if __name__ == "__main__":
    main()
