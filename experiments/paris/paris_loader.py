from pathlib import Path
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

data_dir = (
    Path(__file__).resolve().parents[2]
    / "datasets/paris/processed"
)


class ParisDataset(Dataset):

    def __init__(self, split):

        self.traffic = np.load(
            data_dir / "traffic_normalized.npy",
            mmap_mode="r"
        )

        self.valid = np.load(
            data_dir / "valid_mask.npy",
            mmap_mode="r"
        )

        with np.load(data_dir / "split_indices.npz") as splits:
            self.indices = splits[split]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        t = int(self.indices[index])

        x = self.traffic[t-11:t+1, :, None].copy()

        y = self.traffic[t+1:t+13, :, None].copy()

        mask = self.valid[t+1:t+13, :, None].copy()

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(mask)
        )


if __name__ == "__main__":

    for split in ["train", "val", "test"]:

        dataset = ParisDataset(split)

        loader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False
        )

        x, y, mask = next(iter(loader))

        print(f"\n{split.upper()}")
        print("Samples:", len(dataset))
        print("Input shape:", x.shape)
        print("Target shape:", y.shape)
        print("Mask shape:", mask.shape)
        print("Input finite:", torch.isfinite(x).all().item())
        print("Target finite:", torch.isfinite(y).all().item())
        print("Valid targets:", mask.sum().item())
        print("Target coverage:", mask.float().mean().item())

        assert x.shape == y.shape == mask.shape
        assert torch.isfinite(x).all()
        assert torch.isfinite(y).all()
        assert mask.dtype == torch.bool

    with np.load(data_dir / "split_indices.npz") as splits:

        assert splits["train"][-1] + 12 <= splits["val"][0]
        assert splits["val"][-1] + 12 <= splits["test"][0]

    print("\nNo overlapping prediction targets: PASSED")

    features = torch.load(
        data_dir / "paris_feature_matrix.pt",
        map_location="cpu",
        weights_only=True
    )

    assert features.shape == (1391, 2)
    assert torch.isfinite(features).all()

    print("Feature matrix:", features.shape)
    print("PARIS LOADER TEST PASSED")
