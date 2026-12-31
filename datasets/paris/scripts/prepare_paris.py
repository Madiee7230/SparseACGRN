from pathlib import Path
import json
import zipfile
import subprocess
import pandas as pd
import numpy as np

# Dataset directories
root = Path(__file__).resolve().parents[1]
raw_dir = root / "raw"
save_dir = root / "processed"

# Select road links
coverage = pd.read_csv(raw_dir / "paris_sensor_coverage.csv")

geo = pd.read_csv(
    raw_dir / "paris_sensor_reference.csv", sep=";"
)

geo["date_debut"] = pd.to_datetime(
    geo["date_debut"], utc=True, errors="coerce"
)

geo["date_fin"] = pd.to_datetime(
    geo["date_fin"], utc=True, errors="coerce"
)

start = pd.Timestamp(
    "2021-01-01", tz="Europe/Paris"
).tz_convert("UTC")

end = pd.Timestamp(
    "2023-01-01", tz="Europe/Paris"
).tz_convert("UTC")

stable = geo[
    (geo["date_debut"] <= start)
    & (geo["date_fin"] >= end)
].copy()

locations = stable.groupby("iu_ac")["geo_point_2d"].nunique()
stable_ids = locations[locations == 1].index

sensor_ids = np.sort(
    coverage.loc[
        (coverage["train_coverage"] >= 0.90)
        & coverage["sensor_id"].isin(stable_ids),
        "sensor_id"
    ].to_numpy(dtype=np.int64)
)

assert len(sensor_ids) == 1391

sensor_index = pd.Index(sensor_ids)

# Geographic coordinates in the same order as traffic columns
geo = stable.drop_duplicates("iu_ac")
geo = geo.set_index("iu_ac").loc[sensor_ids]

coords = geo["geo_point_2d"].str.split(
    ",", n=1, expand=True
)

sensor_locations = pd.DataFrame({
    "sensor_id": sensor_ids,
    "lat": pd.to_numeric(coords[0]).to_numpy(),
    "lon": pd.to_numeric(coords[1]).to_numpy()
})

assert np.isfinite(sensor_locations[["lat", "lon"]]).all().all()
assert sensor_locations["lat"].between(48, 49).all()
assert sensor_locations["lon"].between(1, 3).all()

# Hourly time grid
timestamps = pd.date_range(
    "2021-01-01 01:00:00",
    "2023-01-01 00:00:00",
    freq="h"
)

shape = (len(timestamps), len(sensor_ids))

traffic_sum = np.zeros(shape, dtype=np.float64)
counts = np.zeros(shape, dtype=np.uint32)

print("Selected road links:", len(sensor_ids))
print("Hourly timestamps:", len(timestamps))

# Load traffic directly from ZIP archives
for year in [2021, 2022]:

    archive = raw_dir / f"paris_traffic_{year}.zip"

    with zipfile.ZipFile(archive) as z:
        files = sorted(
            name for name in z.namelist()
            if name.endswith(".txt")
        )

    for i, filename in enumerate(files, 1):

        process = subprocess.Popen(
            ["unzip", "-p", str(archive), filename],
            stdout=subprocess.PIPE
        )

        df = pd.read_csv(
            process.stdout,
            sep=";",
            usecols=["iu_ac", "t_1h", "q"],
            encoding_errors="replace",
            low_memory=False
        )

        process.stdout.close()

        if process.wait() != 0:
            raise RuntimeError(f"Unable to read {filename}")

        times = pd.to_datetime(df["t_1h"], errors="coerce")

        flow = pd.to_numeric(
            df["q"], errors="coerce"
        ).to_numpy(dtype=float)

        rows = timestamps.get_indexer(times)
        cols = sensor_index.get_indexer(df["iu_ac"])

        valid = (
            (rows >= 0)
            & (cols >= 0)
            & np.isfinite(flow)
            & (flow >= 0)
        )

        np.add.at(
            traffic_sum,
            (rows[valid], cols[valid]),
            flow[valid]
        )

        np.add.at(
            counts,
            (rows[valid], cols[valid]),
            1
        )

        print(f"{year}: File {i}/{len(files)} processed")

# Average duplicate observations
valid = counts > 0

traffic = np.full(shape, np.nan, dtype=np.float32)

traffic[valid] = (
    traffic_sum[valid] / counts[valid]
).astype(np.float32)

# Chronological splits
history = 12
horizon = 12

train_end = int(len(timestamps) * 0.6)
val_end = int(len(timestamps) * 0.8)

train = np.arange(history - 1, train_end - horizon)
val = np.arange(train_end - 1, val_end - horizon)
test = np.arange(val_end - 1, len(timestamps) - horizon)

# Exclude windows with no observed prediction targets
target_counts = np.concatenate(
    ([0], np.cumsum(valid.sum(axis=1)))
)

def usable_windows(indices):
    counts = (
        target_counts[indices + horizon + 1]
        - target_counts[indices + 1]
    )
    return indices[counts > 0]

train = usable_windows(train)
val = usable_windows(val)
test = usable_windows(test)

# Normalize using observed training readings only
training_values = traffic[:train_end][valid[:train_end]]

mean = float(training_values.mean(dtype=np.float64))
std = float(training_values.std(dtype=np.float64))

assert np.isfinite(mean)
assert np.isfinite(std) and std > 0

# Missing readings become zero in normalized units
traffic[~valid] = mean
traffic = ((traffic - mean) / std).astype(np.float32)

assert np.isfinite(traffic).all()

# Save processed dataset
np.save(save_dir / "traffic_normalized.npy", traffic)
np.save(save_dir / "valid_mask.npy", valid)
np.save(save_dir / "sensor_ids.npy", sensor_ids)

np.savez(
    save_dir / "split_indices.npz",
    train=train, val=val, test=test
)

np.save(
    save_dir / "timestamps.npy",
    timestamps.to_numpy()
)

sensor_locations.to_csv(
    save_dir / "sensor_locations.csv", index=False
)

metadata = {
    "num_sensors": len(sensor_ids),
    "num_timesteps": len(timestamps),
    "history": history,
    "horizon": horizon,
    "interval_minutes": 60,
    "mean": mean,
    "std": std,
    "train_samples": len(train),
    "val_samples": len(val),
    "test_samples": len(test),
    "train_coverage": float(valid[:train_end].mean()),
    "validation_coverage": float(valid[train_end:val_end].mean()),
    "test_coverage": float(valid[val_end:].mean()),
    "missing_count": int((~valid).sum()),
    "duplicate_observation_cells": int((counts > 1).sum()),
    "minimum_training_coverage": 0.90,
    "missing_policy": "Training mean imputation and target masking",
    "duplicate_policy": "Average valid readings for identical road ID and hourly timestamp",
    "zero_policy": "Preserve observed zeros"
}

with open(save_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n===== PARIS PROCESSED DATASET =====")
print("Traffic shape:", traffic.shape)
print("Validity mask shape:", valid.shape)
print(json.dumps(metadata, indent=2))

print("\nPARIS DATA PREPARATION COMPLETE")
