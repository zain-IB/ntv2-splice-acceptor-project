import torch
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForMaskedLM
from torch.utils.data import DataLoader
from scripts.audit_dataset import train_dataset, validation_dataset
from src.model import ntv2_classifier
from torch import nn
from src.data import SpliceDataset, collate_fn

tokenizer = AutoTokenizer.from_pretrained(
    "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    trust_remote_code=True
)
model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", trust_remote_code=True)

if torch.cuda.is_available():
    device = "cuda"       # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = "mps"        # Apple GPU
else:
    device = "cpu"

print(f"Using device: {device}")


splice_dataset = SpliceDataset(train_dataset)

#splice_dataset = SpliceDataset(
#    train_dataset.select(range(32)))

#validation_splice_dataset = SpliceDataset(validation_dataset.select(range(16)))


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

use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp) #Used to scale the size of gradients during backpropagation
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

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp,):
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
    total_loss = 0.0
    correct = 0
    n_examples = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}
            y = batch["labels"]

            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=use_amp
            ):
                pred = model(batch)

            # CrossEntropyLoss uses the mean loss of this batch by default.
            batch_loss = loss_fn(pred.float(), y)
            if not torch.isfinite(batch_loss).item():
                raise ValueError("Validation loss is not finite; check model outputs.")

            batch_size = y.size(0)
            total_loss += batch_loss.item() * batch_size
            correct += (pred.argmax(dim=1) == y).sum().item()
            n_examples += batch_size

    if n_examples == 0:
        raise ValueError("Validation loader did not produce any examples.")

    # Ordinary Python numbers can be saved as CSV/JSON.
    metrics = {
        "loss": total_loss / n_examples,
        "accuracy": correct / n_examples,  # Fraction between 0 and 1.
        "n_examples": n_examples,
    }
    print(
        f"Validation: accuracy={100 * metrics['accuracy']:.2f}%, "
        f"loss={metrics['loss']:.6f}, n={n_examples}"
    )
    return metrics


def save_checkpoint(checkpoint, path):
    # Complete the new file before replacing the previous checkpoint.
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def run_training(
    loader, validation_loader, classifier, criterion, optimizer, scaler,
    max_steps, run_dir, config,
):
    if max_steps <= 0:
        raise ValueError("max_steps must be positive.")

    # Refuse to overwrite another run's output directory.
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    print(f"Saving this run to: {run_dir}")
    global_steps = 0
    training_pass = 0
    best_val_loss = float("inf")
    best_training_pass = 0
    history = []

    while global_steps < max_steps:
        training_pass += 1
        previous_steps = global_steps
        global_steps = train_loop(
            loader, classifier, criterion, optimizer, scaler,
            max_steps, global_steps,
        )
        if global_steps == previous_steps:
            raise ValueError("Training loader did not produce any batches.")

        metrics = validation_loop(validation_loader, classifier, criterion)
        is_best = metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = metrics["loss"]
            best_training_pass = training_pass

        # The final pass may be partial when max_steps is reached.
        row = {
            "training_pass": training_pass,
            "global_steps": global_steps,
            "batches_this_pass": global_steps - previous_steps,
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_n_examples": metrics["n_examples"],
            "new_best": is_best,
        }
        history.append(row)

        checkpoint = {
            # This includes the frozen backbone AND the trained head.
            "model_state_dict": classifier.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "global_steps": global_steps,
            "training_pass": training_pass,
            "validation_metrics": metrics,
            "best_val_loss": best_val_loss,
            "best_training_pass": best_training_pass,
            "history": history,
            "config": config,
        }

        # Save immediately: state_dict tensors reference the current weights.
        if is_best:
            save_checkpoint(checkpoint, run_dir / "best.pt")
            print(f"Saved new best checkpoint: validation loss={best_val_loss:.6f}")
        save_checkpoint(checkpoint, run_dir / "last.pt")

        history_path = run_dir / "history.csv"
        temporary_history = history_path.with_suffix(".tmp")
        with temporary_history.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        temporary_history.replace(history_path)

    print(f"Best validation loss: {best_val_loss:.6f} (pass {best_training_pass})")
    print(f"Results saved to: {run_dir}")
    return history


max_steps = 10_000
run_name = datetime.now(timezone.utc).strftime("ntv2_head_%Y%m%d_%H%M%S_%f")
run_dir = Path(__file__).resolve().parents[1] / "results" / run_name
config = {
    "model_id": "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    "backbone_revision": getattr(model.config, "_commit_hash", None),
    "dataset_id": "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
    "task": "splice_sites_acceptors",
    "validation_chromosome": "chr19",
    "training": "frozen_backbone_and_trainable_head",
    "batch_size": loader.batch_size,
    "validation_batch_size": validation_loader.batch_size,
    "train_n": len(splice_dataset),
    "validation_n": len(validation_splice_dataset),
    "learning_rate": optimizer.param_groups[0]["lr"],
    "max_steps": max_steps,
    "step_definition": "processed_training_batches",
    "selection_metric": "validation_loss",
    "selection_mode": "min",
    "device": device,
    "precision": "float16_amp" if use_amp else "float32",
    "torch_version": str(torch.__version__),
}

run_training(
    loader, validation_loader, classifier, criterion, optimizer, scaler,
    max_steps, run_dir, config,
)