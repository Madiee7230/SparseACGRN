import json
import numpy as np
import torch
import torch.nn.functional as F

from entmax import entmax15


@torch.no_grad()
def graph_statistics(model, args, save_dir=None):

    embeddings = model.node_embeddings
    logits = F.relu(embeddings @ embeddings.T)

    raw_ks = None
    safe_ks = None

    # Feature-k
    if hasattr(model, "limiting_k_mlp"):

        raw_ks = model.limiting_k_mlp(
            model.node_location_features
        )

    # Dynamic-k
    elif hasattr(model, "limiting_ks"):

        raw_ks = model.limiting_ks

    # Adaptive sparse graph
    if raw_ks is not None:

        safe_ks = F.softplus(raw_ks) + 1e-4
        adjacency = entmax15(logits / safe_ks, dim=-1)

    # Fixed-k graph
    elif hasattr(args, "limiting_k"):

        values, indices = torch.topk(
            logits, k=args.limiting_k, dim=-1
        )

        masked = torch.full_like(logits, float("-inf"))
        masked.scatter_(-1, indices, values)

        adjacency = F.softmax(masked, dim=-1)

    # Dense baseline graph
    else:

        adjacency = F.softmax(logits, dim=-1)

    assert torch.isfinite(adjacency).all()

    row_sums = adjacency.sum(dim=-1)
    max_error = (row_sums - 1.0).abs().max().item()

    if not torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-5
    ):
        print(f"Normalization error: {max_error:.8e}", flush=True)

        if safe_ks is not None:
            print(f"Minimum safe k: {safe_ks.min().item():.8f}", flush=True)
            print(f"Maximum safe k: {safe_ks.max().item():.8f}", flush=True)

    if max_error > 1e-4 and safe_ks is not None:
        adjacency64 = entmax15(
            logits.double() / safe_ks.double(),
            dim=-1
        )
        error64 = (adjacency64.sum(dim=-1) - 1.0).abs().max().item()
        print(f"Float64 normalization error: {error64:.8e}", flush=True)

    assert max_error <= 1e-3, (
        f"Adjacency normalization failed: {max_error}"
    )

    # Actual non-zero graph connections per node
    connections = (adjacency > 0).sum(dim=-1)

    stats = {
        "num_nodes": int(adjacency.shape[0]),
        "total_connections": int(connections.sum().item()),
        "mean_connections": float(connections.float().mean()),
        "min_connections": int(connections.min()),
        "max_connections": int(connections.max()),
        "single_connection_nodes": int((connections == 1).sum()),
        "sparsity_percent": float(
            100 * (adjacency == 0).float().mean()
        )
    }

    if raw_ks is not None:

        stats.update({
            "mean_raw_k": float(raw_ks.mean()),
            "mean_safe_k": float(safe_ks.mean()),
            "min_safe_k": float(safe_ks.min()),
            "max_safe_k": float(safe_ks.max())
        })

    # Save the graph of the best model.
    if save_dir is not None:

        np.save(
            save_dir / "adjacency_matrix.npy",
            adjacency.cpu().numpy()
        )

        degrees = connections.cpu().numpy()

        np.save(save_dir / "node_connections.npy", degrees)

        columns = [
            np.arange(len(degrees)),
            degrees
        ]

        headers = ["node_index", "connections"]

        if raw_ks is not None:

            raw = raw_ks.cpu().numpy().reshape(-1)
            safe = safe_ks.cpu().numpy().reshape(-1)

            np.save(save_dir / "raw_k_values.npy", raw)
            np.save(save_dir / "safe_k_values.npy", safe)

            columns.extend([raw, safe])
            headers.extend(["raw_k", "safe_k"])

        np.savetxt(
            save_dir / "sensor_sparsity.csv",
            np.column_stack(columns),
            delimiter=",",
            header=",".join(headers),
            comments=""
        )

        with open(save_dir / "graph_metrics.json", "w") as f:
            json.dump(stats, f, indent=2)

    return stats
