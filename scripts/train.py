import torch
import math
from transformers import AutoTokenizer, AutoModelForMaskedLM
from torch.utils.data import DataLoader
from scripts.audit_dataset import train_dataset, validation_dataset
from src.model import ntv2_classifier
from torch import nn
from src.data import SpliceDataset, collate_fn
from torch.optim.lr_scheduler import LinearLR, LambdaLR, SequentialLR

tokenizer = AutoTokenizer.from_pretrained(
    "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    trust_remote_code=True
)
model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", trust_remote_code=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'


splice_dataset = SpliceDataset(train_dataset)


loader = DataLoader(
    splice_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=lambda batch: collate_fn(batch, tokenizer)
)
validation_splice_dataset = SpliceDataset(validation_dataset)

validation_loader = DataLoader(validation_splice_dataset,
                                batch_size=4, 
                                shuffle=False,
                                collate_fn=lambda batch: collate_fn(batch, tokenizer) 
                            )

classifier = ntv2_classifier(model)
classifier = classifier.to(device=device)

criterion = nn.CrossEntropyLoss()

for p in classifier.backbone.parameters():
    p.requires_grad = False

trainable_ps = filter(lambda p: p.requires_grad, classifier.parameters())

learning_rate = 3e-3

optimizer = torch.optim.Adam(trainable_ps, lr = learning_rate)

linear_scheduler = LinearLR(optimizer=optimizer, start_factor=0.5, total_iters= 16000)

lambda_scheduler = LambdaLR(optimizer=optimizer, lr_lambda=lambda epoch: math.sqrt(1/(epoch+1)) )

sequential_scheduler = SequentialLR(optimizer=optimizer, schedulers=[linear_scheduler, lambda_scheduler], milestones=[16000])

scaler = torch.amp.GradScaler("cuda") #Used to scale the size of gradients during backpropagation
    # When training uses float16, very small gradients can round down to zero(underflow), losing information needed
    # to update the model

def train_loop(dataloader, model, loss_fn, optimizer, scaler, max_steps, global_steps):
    size = len(dataloader.dataset)

    model.train()
    model.backbone.eval()# train only the classifier

    for batch_no, batch in enumerate(dataloader):

        if global_steps >= max_steps:
            break

        batch = {
                 key : value.to(device)
                 for key, value in batch.items()
                    }

        with torch.autocast(device_type=device, dtype=torch.float16):
            batch = {
                key : value.to(device)
                for key, value in batch.items()
            }
            y = batch["labels"]
            pred = model(batch)
            loss = loss_fn(pred, y)

        scaler.scale(loss).backward() # Backpropagate using scaled loss
        scaler.step(optimizer=optimizer)# Unscale gradients and update if all valued are finite
        global_steps+=1
        scaler.update() # Adjust scale for future iterations
        optimizer.zero_grad() # prevents gradient accumulation
        
        print(f"Step {global_steps}/{max_steps}, loss = {loss.item()}")

    return global_steps


def validation_loop(dataloader, model, loss_fn):
     model.eval()
     size = len(dataloader.dataset)
     num_batches = len(dataloader)
     test_loss, correct = 0,0 

     with torch.no_grad():
         for batch in dataloader:
              batch = {
                         key : value.to(device)
                         for key, value in batch.items()
                               }
              with torch.autocast(device_type=device, dtype=torch.float16):
                 
                 y = batch["labels"]
                 pred = model(batch)

              test_loss += loss_fn(pred, y).item()
              correct += (pred.argmax(1) == y).type(torch.float).sum().item()

     test_loss /= num_batches
     correct /= size
     print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")


max_steps = 10_000
global_steps = 0


while global_steps <= max_steps:
    print(f"Step {g+1}\n-------------------------------")
    global_steps = train_loop(loader, classifier, criterion, optimizer,scaler, max_steps, global_steps)
    validation_loop(validation_loader, classifier, criterion)
    






    
