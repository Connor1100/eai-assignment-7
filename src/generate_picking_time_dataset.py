import numpy as np


def generate_picking_time_dataset(n=400, seed=42):
    """Generate warehouse picking-time dataset with nonlinear effects.
    Returns (X, y, feature_names) where X has shape (n, 5).
    """
    rng = np.random.default_rng(seed)
    # --- Sample features ---
    distance = rng.uniform(2, 30, n)  # meters
    load = rng.uniform(1, 50, n)  # kg
    congestion = rng.poisson(1.5, n).astype(float)  # count
    battery = rng.beta(5, 2, n)  # [0, 1], skewed high
    aisle_width = rng.uniform(1.5, 3.0, n)  # meters
    # --- True relationship ---
    y = (
        5.0  # base picking time (seconds)
        + 0.8 * distance  # linear: farther = slower
        + 0.15 * load  # linear: heavier = slower
        + 0.4 * congestion * distance  # NONLINEAR: interaction term
        + 12.0 * (battery < 0.2).astype(float)  # NONLINEAR: threshold effect
        - 2.0 * aisle_width  # linear: wider aisle = faster
        + 0.01 * distance**2  # NONLINEAR: mild quadratic
    )
    # --- Observation noise ---
    y = y + rng.normal(0, 2.0, n)
    # --- Assemble feature matrix ---
    X = np.column_stack([distance, load, congestion, battery, aisle_width])
    feature_names = ["distance", "load", "congestion", "battery", "aisle_width"]
    return X, y, feature_names


X, y, names = generate_picking_time_dataset(n=400, seed=42)
print(f"Dataset shape: X = {X.shape}, y = {y.shape}")
print(f"Features: {names}")
print(f"Target range: [{y.min():.1f}, {y.max():.1f}], mean = {y.mean():.1f} sec")


np.savez(
    "picking_time_data.npz",
    X=X,
    y=y,
    feature_names=names,
)
print("Saved picking_time_data.npz")
