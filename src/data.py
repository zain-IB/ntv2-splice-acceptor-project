import torch
from torch.utils.data import DataLoader

class SpliceDataset(torch.utils.data.Dataset):

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

def collate_fn(batch, tokenizer):
     sequences = [item["sequence"] for item in batch]
     labels = [item["label"] for item in batch]
        
     tokens = tokenizer(sequences, padding = True, return_tensors = "pt")

     tokens["labels"] = torch.tensor(labels)

     return tokens





