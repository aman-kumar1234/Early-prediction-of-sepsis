"""Score one or more Challenge-format .psv patient records."""
import argparse
from pathlib import Path

import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/sepsis_model.joblib"))
    parser.add_argument("--input", type=Path, required=True,
                        help="A .psv patient file or a directory containing .psv files")
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    files = sorted(args.input.rglob("*.psv")) if args.input.is_dir() else [args.input]
    if not files:
        raise FileNotFoundError(f"No .psv files found at {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for file in files:
        frame = pd.read_csv(file, sep="|")
        X = frame.reindex(columns=bundle["features"]).apply(pd.to_numeric, errors="coerce")
        probability = bundle["model"].predict_proba(X)[:, 1]
        result = frame.copy()
        result["SepsisRisk"] = probability
        result["SepsisPrediction"] = (probability >= bundle["threshold"]).astype(int)
        destination = args.output_dir / f"{file.stem}_predictions.csv"
        result.to_csv(destination, index=False)
        print(destination)


if __name__ == "__main__":
    main()
