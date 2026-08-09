# -*- coding: utf-8 -*-
"""
Created on Mon Mar  6 12:22:38 2023

@author: AndreasMiltiadous
"""

import torch
import pickle
import numpy as np


class mlcDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        path,
        feature1="power",
        feature2="entropy",
        transform=None,
    ):

        with open(path, "rb") as f:
            self.data = pickle.load(f)

        self.feature1 = feature1
        self.feature2 = feature2

        self.x1 = self.data[self.feature1]
        self.x2 = self.data[self.feature2]

        self.y = self.data["label"]
        self.subj = self.data["subj"]

    #######################################################

    def __len__(self):
        return len(self.data)

    #######################################################

    def __getitem__(self, index):

        input1 = torch.tensor(
            np.array(self.x1.iloc[index]),
            dtype=torch.float32
        )

        input2 = torch.tensor(
            np.array(self.x2.iloc[index]),
            dtype=torch.float32
        )

        label = torch.tensor(
            self.y.iloc[index],
            dtype=torch.float32
        )

        return input1, input2, label, index


class lpgo_dataset(mlcDataset):

    def __init__(
        self,
        path,
        idx,
        feature1="power",
        feature2="entropy",
        transform=None,
    ):

        super().__init__(
            path,
            feature1=feature1,
            feature2=feature2,
            transform=transform,
        )

        self.data = self.data.loc[idx].reset_index(drop=True)

        self.x1 = self.data[self.feature1]
        self.x2 = self.data[self.feature2]
        self.y = self.data["label"]
        self.subj = self.data["subj"]