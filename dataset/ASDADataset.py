import torch
import os
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision import datasets
from .image_list import ImageList, MNISTWithIndex, SVHNWithIndex
from .Tabular_list import TabularList, tabular_split
from .preprocess import *

class ASDADataset:
    # Active Semi-supervised DA Dataset class
    def __init__(self, dataset, domain, data_dir, num_classes, batch_size=128, num_workers=4, transforms=None):
        self.dataset = dataset
        self.domain = domain
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_classes = num_classes
        self.train_loader, self.valid_loader, self.test_loader = None, None, None

        self.build_dsets(transforms)

    def get_num_classes(self):
        return self.num_classes

    def get_dsets(self):
        return self.train_dataset, self.query_dataset, self.valid_dataset, self.test_dataset

    def build_dsets(self, transforms=None):
        # assert transforms is not None
        if self.dataset == "digits":
            if self.domain == "mnist":
                train_dataset = MNISTWithIndex(self.data_dir, train=True, download=True, transform=transforms['train'])
                query_dataset = MNISTWithIndex(self.data_dir, train=True, download=True, transform=transforms['query'])
                valid_dataset = MNISTWithIndex(self.data_dir, train=True, download=True, transform=transforms['test'])
                test_dataset = MNISTWithIndex(self.data_dir, train=False, download=True, transform=transforms['test'])
            else:
                train_dataset = SVHNWithIndex(self.data_dir, split='train', download=True, transform=transforms['train'])
                query_dataset = SVHNWithIndex(self.data_dir, split='train', download=True, transform=transforms['query'])
                valid_dataset = SVHNWithIndex(self.data_dir, split='train', download=True, transform=transforms['test'])
                test_dataset = SVHNWithIndex(self.data_dir, split='test', download=True, transform=transforms['test'])
        elif self.dataset in ["accident", "taxi"]:
            # Load full data
            if self.dataset == "accident":
                X, y, _ = get_data("accident", self.domain, True, self.data_dir)
            elif self.dataset == "taxi":
                domain_file = os.path.join(self.data_dir, f'{self.domain}_clean.csv')
                X, y, _ = get_data("taxi", self.domain, True, domain_file)
                # if self.domain == "nyc":
                #     X, y, _ = get_data("taxi", "nyc", True, './datasets/Taxi/nyc_clean.csv')
                # elif self.domain == "bog":
                #     X, y, _ = get_data("taxi", "bog", True, './datasets/Taxi/bog_clean.csv')
                # elif self.domain == "mex":
                #     X, y, _ = get_data("taxi", "mex", True, './datasets/Taxi/mex_clean.csv')
                # elif self.domain == "uio":
                #     X, y, _ = get_data("taxi", "uio", True, './datasets/Taxi/uio_clean.csv')
            else:
                raise ValueError(f"Unknown dataset: {self.dataset}")
            # Ensure numpy
            X = X.numpy() if torch.is_tensor(X) else np.array(X)
            y = y.numpy() if torch.is_tensor(y) else np.array(y)

            # Single line for splitting
            train_idx, _, test_idx = tabular_split(len(X),
                                                                    train_ratio=0.6,
                                                                    valid_ratio=0.0,
                                                                    test_ratio=0.4,
                                                                    random_seed=42)
            valid_idx = train_idx
            # Create subsets
            train_dataset = TabularList(X[train_idx], y[train_idx], transform=None)
            query_dataset = TabularList(X[train_idx], y[train_idx], transform=None)
            valid_dataset = TabularList(X[valid_idx], y[valid_idx], transform=None)
            test_dataset = TabularList(X[test_idx], y[test_idx], transform=None)
        else:
            if self.dataset == "domainnet":
                train_list = open(os.path.join(self.data_dir, "image_list", self.dataset, self.domain+"_train.txt")).readlines()
                test_list = open(os.path.join(self.data_dir, "image_list", self.dataset, self.domain+"_test.txt")).readlines()
                valid_list = train_list.copy()
            else:
                train_list = open(os.path.join(self.data_dir, "image_list", self.dataset, self.domain+".txt")).readlines()
                test_list = train_list.copy()
                valid_list = train_list.copy()

            train_dataset = ImageList(train_list, root=self.data_dir, transform=transforms['train'])
            query_dataset = ImageList(train_list, root=self.data_dir, transform=transforms['query'])
            valid_dataset = ImageList(valid_list, root=self.data_dir, transform=transforms['test'])
            test_dataset = ImageList(test_list, root=self.data_dir, transform=transforms['test'])

        self.train_dataset = train_dataset
        self.query_dataset = query_dataset
        self.valid_dataset = valid_dataset
        self.test_dataset = test_dataset


    def get_loaders(self, valid_type='val', valid_ratio=1.0, rebuilt=False):

        if self.train_loader and self.valid_loader and self.test_loader and not rebuilt:
            return self.train_loader, self.valid_loader, self.test_loader

        num_train = len(self.train_dataset)
        self.train_size = num_train

        if valid_type == 'split':
            indices = list(range(num_train))
            split = int(np.floor(valid_ratio * num_train))
            np.random.shuffle(indices)
            train_idx, valid_idx = indices[split:], indices[:split]

        elif valid_type == 'val':
            train_idx = np.arange(len(self.train_dataset))
            if valid_ratio == 1.0:
                valid_idx = np.arange(len(self.valid_dataset))
            else:
                indices = list(range(len(self.valid_dataset)))
                split = int(np.floor(valid_ratio * num_train))
                np.random.shuffle(indices)
                valid_idx = indices[:split]
        else:
            raise NotImplementedError

        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, sampler=train_sampler, \
                                                   batch_size=self.batch_size, num_workers=self.num_workers)
        self.valid_loader = torch.utils.data.DataLoader(self.valid_dataset, sampler=valid_sampler, batch_size=self.batch_size,
                                                 num_workers=self.num_workers)
        self.test_loader = torch.utils.data.DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

        self.train_idx = train_idx
        self.valid_idx = valid_idx

        return self.train_loader, self.valid_loader, self.test_loader
