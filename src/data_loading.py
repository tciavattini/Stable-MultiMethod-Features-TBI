from pathlib import Path
import numpy as np
import csv
from subsample import subsample, subsample_binary

# ----------------------------------------------
# Robust path handling
# ----------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

def load_csvs():
    dataset_path = DATA_DIR / "dataset.csv"
    labels_path  = DATA_DIR / "labels.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels not found: {labels_path}")

    # Load data
    with open(dataset_path, "r", newline="") as f:
        reader = csv.reader(f)
        data = list(reader)

    # Load labels
    with open(labels_path, "r", newline="") as f:
        reader = csv.reader(f)
        labels = list(reader)

    return data, labels

def get_data(subsamp=False, binary=False, n_per_class=None, sentinel=np.nan):
    """
    Returns X, Y as numpy arrays.
    - subsamp=False by default: avoids accidental order-dependent undersampling.
    - If subsamp=True, you must provide n_per_class (int).
    - binary=False: original 3-class; binary=True: expects labels in {1,3} and uses subsample_binary.
    """

    data, labels = load_csvs()

    # labels to int
    y = np.array(labels).T[0].tolist()
    y = [int(v) for v in y]

    # data to float
    # If you can have missing tokens, replace float(x) with a small parser.
    X = []
    for row in data:
            # Parse 'nan' string as np.nan
            X.append([float(x) if x not in ('nan', 'NaN', '') else np.nan for x in row])

    if not subsamp:
        return np.asarray(X, dtype=float), np.asarray(y, dtype=int)

    if n_per_class is None:
        raise ValueError("If subsamp=True you must pass n_per_class (int).")

    func = subsample_binary if binary else subsample
    Xs, ys = func(X[:], y[:], int(n_per_class))
    return np.asarray(Xs, dtype=float), np.asarray(ys, dtype=int)