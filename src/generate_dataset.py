import numpy as np

data = np.load("picking_time_data.npz")
X, y = data["X"], data["y"]  # (400, 5) and (400,)
feature_names = list(data["feature_names"])
