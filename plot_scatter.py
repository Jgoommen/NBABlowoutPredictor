import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# load data and model (same chronological 80/20 split as train_model.py)
df = pd.read_csv("nbaMatchups.csv")
df["GAME_DATE_HOME"] = pd.to_datetime(df["GAME_DATE_HOME"])
df = df.sort_values("GAME_DATE_HOME").reset_index(drop=True)

feature_cols = joblib.load("model_feature_cols.pkl")
model = joblib.load("model_point_diff.pkl")

test_df = df.iloc[int(len(df) * 0.8):]
pred = model.predict(test_df[feature_cols])
actual = test_df["POINT_DIFF"].values

mae = mean_absolute_error(actual, pred)
rmse = np.sqrt(mean_squared_error(actual, pred))

# average actual result within each range of predicted margin (the green line)
bins = np.linspace(pred.min(), pred.max(), 9)
bin_idx = np.digitize(pred, bins)
bin_x, bin_y = [], []
for i in range(1, 10):
    mask = bin_idx == i
    if mask.sum() >= 15:  # skip bins with too few games
        bin_x.append(pred[mask].mean())
        bin_y.append(actual[mask].mean())

# plot
plt.rcParams.update({"font.size": 16})
fig, ax = plt.subplots(figsize=(10, 7), dpi=200)

ax.scatter(pred, actual, s=22, alpha=0.35, color="#1f77b4",
           edgecolors="none", label="Test games")
ax.plot([-45, 45], [-45, 45], "--", color="#d62728", lw=2.5,
        label="Perfect prediction")
ax.plot(bin_x, bin_y, "o-", color="#2ca02c", lw=3, ms=8,
        label="Average actual result per prediction range")

ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8)
ax.set_xlim(-20, 25)
ax.set_ylim(-45, 45)
ax.set_xlabel("Predicted point differential (home − away)")
ax.set_ylabel("Actual point differential (home − away)")
ax.set_title("Random Forest: Predicted vs. Actual Margin (Test Set)",
             fontweight="bold")
ax.text(0.03, 0.97,
        f"n = {len(actual)} games\nMAE = {mae:.1f} pts\nRMSE = {rmse:.1f} pts",
        transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round", fc="white", ec="gray"))
ax.legend(loc="lower right", fontsize=13, framealpha=0.95)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("predicted_vs_actual.png")
plt.show()