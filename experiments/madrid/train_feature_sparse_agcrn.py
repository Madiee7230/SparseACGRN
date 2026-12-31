import fcntl
import time
import json
import torch
import torch.nn as nn
from model.SparseLoss import SparseLoss

from pathlib import Path
from types import SimpleNamespace
from torch.utils.data import DataLoader

from experiments.madrid.madrid_loader import MadridDataset
from experiments.graph_metrics import graph_statistics
from model.FeatureSparseAGCRN.FeatureSparseAGCRN import FeatureSparseAGCRN

torch.manual_seed(42)
torch.set_num_threads(4)

if not torch.cuda.is_available():
    raise RuntimeError("GPU not available")

device = torch.device("cuda")

# Project directories
root = Path(__file__).resolve().parents[2]

save_dir = root / "experiments/results/madrid/feature_sparse_agcrn"
save_dir.mkdir(parents=True, exist_ok=True)

# Prevent duplicate training
lock_dir = root / ".madrid_model_locks"
lock_dir.mkdir(parents=True, exist_ok=True)

model_lock = open(lock_dir / "train_feature_sparse_agcrn.lock", "a")
fcntl.flock(model_lock.fileno(), fcntl.LOCK_EX)

if (save_dir / "COMPLETED").exists():
    print("Experiment already completed.")
    raise SystemExit(0)

log_path = save_dir / "training.log"

def log(message=""):
    print(message, flush=True)

    with log_path.open("a") as f:
        f.write(message + "\n")

data_dir = root / "datasets/madrid/processed"
with open(data_dir / "metadata.json") as f:
    metadata = json.load(f)

mean = float(metadata["mean"])
std = float(metadata["std"])

# Exclude effectively zero actual values from MAPE only.
mape_threshold = 0.001

batch_size = 16
alpha = 0.2

train_loader = DataLoader(
    MadridDataset("train"), batch_size=batch_size, shuffle=True
)
val_loader = DataLoader(
    MadridDataset("val"), batch_size=batch_size
)
test_loader = DataLoader(
    MadridDataset("test"), batch_size=batch_size
)

args = SimpleNamespace(
    num_nodes=553,
    input_dim=1,
    rnn_units=64,
    output_dim=1,
    horizon=12,
    num_layers=2,
    default_graph=False,
    embed_dim=10,
    cheb_k=2,
    node_location_feature_path=str(data_dir / "madrid_feature_matrix.pt")
)

model = FeatureSparseAGCRN(args)

for p in model.parameters():
    if p.dim() > 1:
        nn.init.xavier_uniform_(p)
    else:
        nn.init.uniform_(p)

model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
criterion = SparseLoss(nn.L1Loss(), alpha=alpha)

def train_epoch():
    model.train()
    total = 0
    count = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        pred, limiting_ks = model(x, None)
        loss = criterion(pred, y, limiting_ks)

        if not torch.isfinite(loss):
            raise ValueError("Invalid loss")

        loss.backward()
        optimizer.step()

        total += loss.item() * y.numel()
        count += y.numel()

    return total / count

def evaluate(loader):
    model.eval()
    total_abs = 0
    total_sq = 0
    total_pct = 0.0
    valid_count = 0
    count = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred, limiting_ks = model(x, None)

            error = (pred - y) * std
            total_abs += error.abs().sum().item()
            total_sq += error.square().sum().item()
            count += error.numel()

            # Calculate MAPE in original traffic units.
            actual = y.double() * std + mean
            valid = actual.abs() > mape_threshold

            absolute_error = (
                pred.double() - y.double()
            ).abs() * std

            total_pct += (
                absolute_error[valid] / actual[valid].abs()
            ).sum().item()

            valid_count += valid.sum().item()

    mae = total_abs / count
    rmse = (total_sq / count) ** 0.5

    if valid_count == 0:
        raise ValueError("No valid targets for MAPE")

    mape = 100 * total_pct / valid_count

    return mae, rmse, mape

max_epochs = 100
patience = 20

checkpoint_path = save_dir / "last_checkpoint.pth"

config = {
    "max_epochs": max_epochs,
    "patience": patience,
    "batch_size": batch_size,
    "hidden_units": args.rnn_units,
    "num_layers": args.num_layers,
    "alpha": alpha,
    "num_nodes": args.num_nodes,
    "train_samples": len(train_loader.dataset),
    "val_samples": len(val_loader.dataset),
    "test_samples": len(test_loader.dataset)
}

assert (
    config["train_samples"],
    config["val_samples"],
    config["test_samples"]
) == (12258, 4079, 4090)

def atomic_save(obj, path):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)

best_mae = float("inf")
best_state = None
no_improvement = 0
history = []
start_epoch = 1

if checkpoint_path.exists():

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["config"] != config:
        raise ValueError("Checkpoint configuration mismatch")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    best_mae = checkpoint["best_mae"]
    best_state = checkpoint["best_state"]
    no_improvement = checkpoint["no_improvement"]
    history = checkpoint["history"]
    start_epoch = checkpoint["epoch"] + 1

    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])

    log(f"Resuming from epoch {start_epoch}")

elif (save_dir / "best_model.pth").exists() or (save_dir / "history.json").exists():
    raise RuntimeError("Previous results exist without checkpoint")

log(f"GPU: {torch.cuda.get_device_name(0)}")
log(f"Configuration: {config}")

for epoch in range(start_epoch, max_epochs + 1):

    if no_improvement >= patience:
        break

    start_time = time.perf_counter()

    log(f"Starting epoch {epoch}/{max_epochs}")

    train_loss = train_epoch()

    val_mae, val_rmse, val_mape = evaluate(val_loader)

    if not torch.isfinite(torch.tensor([val_mae, val_rmse, val_mape])).all():
        raise ValueError("Invalid validation metrics")

    graph = graph_statistics(model, args)

    log(
        f"Graph sparsity: {graph['sparsity_percent']:.2f}% | "
        f"Mean connections: {graph['mean_connections']:.2f} | "
        f"Single-connection nodes: {graph['single_connection_nodes']}"
    )

    if "mean_safe_k" in graph:
        log(f"Mean positive k: {graph['mean_safe_k']:.6f}")

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_mape": val_mape,
        "graph": graph
    })

    log(
        f"Epoch {epoch:02d}/{max_epochs} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val MAE: {val_mae:.2f} | "
        f"Val RMSE: {val_rmse:.2f} | "
        f"Val MAPE: {val_mape:.2f}%"
    )

    if val_mae < best_mae:

        best_mae = val_mae
        no_improvement = 0

        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        log(f"New best validation MAE: {best_mae:.2f}")

    else:
        no_improvement += 1

    atomic_save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_mae": best_mae,
        "best_state": best_state,
        "no_improvement": no_improvement,
        "history": history,
        "config": config,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state()
    }, checkpoint_path)

    atomic_save(best_state, save_dir / "best_model.pth")

    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    log(
        f"Epoch duration: "
        f"{(time.perf_counter() - start_time) / 60:.2f} minutes"
    )

    log("Checkpoint saved successfully")

    if no_improvement >= patience:
        log(f"Early stopping at epoch {epoch}")
        break

atomic_save(best_state, save_dir / "best_model.pth")

with open(save_dir / "history.json", "w") as f:
    json.dump(history, f, indent=2)

model.load_state_dict(best_state)

best_graph = graph_statistics(model, args, save_dir)

log(
    f"Best model graph sparsity: "
    f"{best_graph['sparsity_percent']:.2f}%"
)

test_mae, test_rmse, test_mape = evaluate(test_loader)

log("\n=== TEST RESULTS ===")
log(f"MAE: {test_mae:.2f}")
log(f"RMSE: {test_rmse:.2f}")
log(f"MAPE: {test_mape:.4f}%")

with open(save_dir / "test_metrics.json", "w") as f:
    json.dump({
        "mae": test_mae,
        "rmse": test_rmse,
        "mape": test_mape,
        "epochs_completed": len(history),
        "graph": best_graph,
        "config": config
    }, f, indent=2)

(save_dir / "COMPLETED").touch()

log("TRAINING COMPLETED SUCCESSFULLY")
