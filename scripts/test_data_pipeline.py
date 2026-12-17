import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from torch.utils.data import DataLoader
from scripts.audit_dataset import train_dataset
from src.model import ntv2_classifier
from torch import nn
from src.data import SpliceDataset, collate_fn

tokenizer = AutoTokenizer.from_pretrained(
    "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    trust_remote_code=True
)
model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", trust_remote_code=True)

splice_dataset = SpliceDataset(train_dataset)

batch = [
    splice_dataset[0],
    splice_dataset[1]
]

collated = collate_fn(batch, tokenizer)

loader = DataLoader(
    splice_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=lambda batch: collate_fn(batch, tokenizer)
)




batch = next(iter(loader))

# Compute the embeddings
with torch.no_grad():
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"]
    )

classifier = ntv2_classifier(model)

logits = classifier(batch)

print(logits.shape)
print(logits)

criterion = nn.CrossEntropyLoss()

loss = criterion(
    logits,
    batch["labels"]
)

print(loss)

for p in classifier.backbone.parameters():
    p.requires_grad = False

trainable_ps = filter(lambda p: p.requires_grad, classifier.parameters())

learning_rate = 5e-4

optimizer = torch.optim.Adam(trainable_ps, lr = learning_rate)

trainable_params = sum(
    p.numel()
    for p in classifier.parameters()
    if p.requires_grad
)

print(trainable_params)

classifier.train()

batch = next(iter(loader))

optimizer.zero_grad()

logits = classifier(batch)

loss = criterion(logits, batch["labels"])

loss.backward()

classifier_weight_before = classifier.classifier.weight.detach().clone()
backbone_param = next(classifier.backbone.parameters())
backbone_weight_before = backbone_param.detach().clone()

optimizer.step()

classifier_weight_after = classifier.classifier.weight.detach().clone()
backbone_weight_after = backbone_param.detach().clone()

print(loss.item())

print(
    "Classifier changed:",
    not torch.equal(classifier_weight_before, classifier_weight_after)
)

print(
    "Backbone changed:",
    not torch.equal(backbone_weight_before, backbone_weight_after)
)



# print(type(outputs))
# print(outputs.logits.shape)

# print(batch["input_ids"].shape)
# print(batch["attention_mask"].shape)
# print(batch["labels"].shape)
# print(batch["labels"])

# print(collated)
# print(collated.keys())
# print(collated["input_ids"].shape)
# print(collated["attention_mask"].shape)
# print(collated["labels"])
# print(collated)