import torch
from torch.utils.data import Dataset
import numpy as np

class TabularList(Dataset):
    """
    A dataset class for tabular data that mimics ImageList interface.
    Expects X (np.ndarray or torch.Tensor) and y (np.ndarray or list).
    Returns (x, y, index) on __getitem__, compatible with existing pipeline.
    """
    def __init__(self, X, y, transform=None, target_transform=None):
        # Ensure X is float32 tensor, y is long tensor or int
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y).long() if y.dtype != object else torch.tensor(y.astype(int)).long()
        elif isinstance(y, list):
            y = torch.tensor(y).long()

        assert len(X) == len(y), "X and y must have same length"
        self.X = X
        self.y = y
        self.transform = transform  # usually None for tabular, but kept for interface consistency
        self.target_transform = target_transform
        # Since external code only uses samples[i][1] for label, we store (i, y_i)
        self.samples = [(i, int(y_i.item())) for i, y_i in enumerate(self.y)]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        x = self.X[index]
        y = self.y[index].item()  # return scalar label like ImageList

        # Apply transforms if any (e.g., normalization, augmentation)
        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)

        return x, y, index

    def add_item(self, addition):
        # addition: list of (x, y) tuples or indices to add (not commonly used in tabular)
        raise NotImplementedError("add_item not supported for TabularList")

    def remove_item(self, reduced):
        # Not typically needed; we handle via index masking in sampler
        raise NotImplementedError("remove_item not supported for TabularList")


def tabular_split(n_samples, train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    Split indices into train/valid/test sets.

    Args:
        n_samples (int): Total number of samples.
        train_ratio (float): Proportion for training set.
        valid_ratio (float): Proportion for validation set.
        test_ratio (float): Proportion for test set.
        random_seed (int): Random seed for reproducibility.

    Returns:
        tuple: (train_idx, valid_idx, test_idx) as numpy arrays.
    """
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    indices = np.arange(n_samples)
    np.random.seed(random_seed)
    np.random.shuffle(indices)

    n_train = int(train_ratio * n_samples)
    n_valid = int(valid_ratio * n_samples)
    # n_test = n_samples - n_train - n_valid  # auto-adjust for rounding

    train_idx = indices[:n_train]
    valid_idx = indices[n_train:n_train + n_valid]
    test_idx = indices[n_train + n_valid:]

    return train_idx, valid_idx, test_idx