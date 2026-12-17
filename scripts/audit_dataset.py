import numpy as np
import matplotlib.pyplot as plt
import csv
import json
from src.data import SpliceDataset

print("Script started")
from datasets import load_dataset
print("datasets imported")
data_files = {
    "train": "hf://datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised/splice_sites_acceptors/train.parquet",
    "test": "hf://datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised/splice_sites_acceptors/test.parquet"
}

print("Starting download...")

# Import the dataset
dataset = load_dataset("parquet", data_files = data_files)

print("Finished loading")

# You can filter for a given task, if needed



def motif_finder(sequence_array):
    motif_sum = 0
    counts = {}
    reverse = {}
    res1 = 0
    res2 = 0

    AGsum = 0
    CTsum = 0
    for i in range(0, len(sequence_array)):
        for j in range(0, (len(sequence_array[i]) - 1)):

         if(sequence_array[i][j] == 'A') and (sequence_array[i][j+1] == 'G'):
            counts[j] = counts.get(j,0) + 1
            if(j == 298):
                AGsum += 1
            

    for p in range(0, len(sequence_array)):
            for q in range(0, (len(sequence_array[p]) - 1)):
                 if(sequence_array[p][q] == 'C') and (sequence_array[p][q+1] == 'T'):
                    reverse[q] = reverse.get(q,0) + 1
                    if(q == 301):
                        CTsum += 1

    res1 = max(counts, key = counts.get)
    res2 = max(reverse, key = reverse.get)

    # return res1,res2
    positions = range(599)
    ag_counts = [counts.get(i, 0) for i in positions]
    ct_counts = [reverse.get(i, 0) for i in positions]

    plt.plot(positions, ag_counts, label="AG")
    plt.plot(positions, ct_counts, label="CT")

    plt.xlabel("Dinucleotide start position")
    plt.ylabel("Number of sequences containing motif")
    plt.title("Position-wise frequency of AG and CT")
    plt.legend()
    plt.savefig("results/strand_test_motif_counts.png", dpi=300, bbox_inches="tight")
    plt.show()


    # print("==============================="+ "STARTING") 
    # print(counts)   
    # print("===============================") 
    # print(reverse) 

def label_counter(label_array):
    pos_label = 0
    for i in range(0,len(label_array)):
        if label_array[i] == 1:
            pos_label += 1

    return pos_label


def save_strand_motifs(sequence_array, new_file):
    rows = []
    ag_count = 0
    ct_count = 0
    both_count = 0
    neither_count = 0

    for sequence in sequence_array:
        sequence = sequence.upper()

        has_ag = sequence[298:300] == "AG"
        has_ct = sequence[301:303] == "CT"

        strand = ""

        if has_ag:
            ag_count += 1
            strand = "+"

        if has_ct:
            ct_count += 1
            strand = "-"

        if has_ag and has_ct:
            both_count += 1
            strand = " "

        if not has_ag and not has_ct:
            neither_count += 1
            strand = " "

        rows.append({"sequence": sequence, "strand": strand})

    with open(new_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames =["sequence", "strand"])
        writer.writeheader()
        writer.writerows(rows)


def get_chromosomes(chrome_array):
    chrome = set()
    for i in range(0, len(chrome_array)-1):
        chr = chrome_array[i].split(":")[0]
        chrome.add(chr)

    return chrome

validation_dataset = dataset["train"].filter(
    lambda example: example["name"].split(":")[0] == "chr19"
)

train_dataset = dataset["train"].filter(
    lambda example: example["name"].split(":")[0] != "chr19"
)

test_dataset = dataset["test"]

train_chromes = get_chromosomes(dataset["train"][:30000]["name"])
test_chromes = get_chromosomes(dataset["test"][:3000]["name"])

def dataset_split(train_val_seq, split_manifest):
    rows = []
    

    for sequence in train_val_seq:
        split = ""
        chr = sequence.split(":")[0]

        if chr == "chr19":
            split = "validation"
        else:
            split = "train"

        rows.append({"name": sequence, "split": split})

    with open(split_manifest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "split"])
        writer.writeheader()
        writer.writerows(rows)



def save_split_statistics(
    train_dataset,
    validation_dataset,
    test_dataset,
    train_chromosomes,
    validation_chromosomes,
    test_chromosomes,
    output_file="results/split_statistics.json"
):
    split_statistics = {
        "train": {
            "num_examples": len(train_dataset),
            "positive": train_dataset["label"].count(1),
            "negative": train_dataset["label"].count(0),
            "chromosomes": sorted(list(train_chromosomes))
        },

        "validation": {
            "num_examples": len(validation_dataset),
            "positive": validation_dataset["label"].count(1),
            "negative": validation_dataset["label"].count(0),
            "chromosomes": sorted(list(validation_chromosomes))
        },

        "test": {
            "num_examples": len(test_dataset),
            "positive": test_dataset["label"].count(1),
            "negative": test_dataset["label"].count(0),
            "chromosomes": sorted(list(test_chromosomes))
        }
    }

    with open(output_file, "w") as f:
        json.dump(split_statistics, f, indent=4)


# print(motif_finder(dataset["test"][:3000]["sequence"]))
# save_strand_motifs(dataset["train"][:30000]["sequence"], "results/strand_motifs.csv")
# dataset_split(dataset["train"][:30000]["name"], "results/split_manifest.csv")
# print(dataset["train"][:10]["name"])
# print(dataset["train"][:10]["label"])
# print(train_chromes)
# print("===========")
# print(test_chromes)

# save_split_statistics(
#     train_dataset,
#     validation_dataset,
#     test_dataset,
#     train_chromes,
#     ["chr19"],
#     test_chromes
# )

# print(dataset["test"][:3]["sequence"])

# train = SpliceDataset(train_dataset)

# print(len(train))
# print(train[0])
# print()


