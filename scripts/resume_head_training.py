"""Resume the frozen-backbone NT-v2 experiment using compact checkpoints.

Run as a module from the project root after copying this file into scripts/.
The original checkpoints are read only. Each recovery run gets a new directory.
"""

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


FORMAT = "ntv2_frozen_backbone_head_v1"


def cpu_copy(value):
    """Detach small tensors from accelerator memory and from mapped files."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def compact_checkpoint(checkpoint):
    """Keep the learned head and training state, without frozen backbone copies."""
    config = checkpoint["config"]
    if config.get("training") != "frozen_backbone_and_trainable_head":
        raise ValueError("This recovery script is only for a frozen backbone.")
    if not config.get("backbone_revision"):
        raise ValueError("The saved pretrained backbone revision is required.")
    if checkpoint.get("checkpoint_format") == FORMAT:
        head = checkpoint["head_state_dict"]
    elif "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        unexpected = [
            key for key in state
            if not key.startswith(("backbone.", "classifier."))
        ]
        if unexpected:
            raise ValueError(f"Unexpected model state entries: {unexpected}")
        head = {
            key.removeprefix("classifier."): value
            for key, value in state.items() if key.startswith("classifier.")
        }
    else:
        raise ValueError("Unrecognized checkpoint format.")
    if set(head) != {"weight", "bias"}:
        raise ValueError("Expected a single linear classification head.")
    keys = (
        "optimizer_state_dict", "scaler_state_dict", "global_steps",
        "training_pass", "validation_metrics", "best_val_loss",
        "best_training_pass", "history", "config",
    )
    result = {key: cpu_copy(checkpoint[key]) for key in keys}
    result["checkpoint_format"] = FORMAT
    result["head_state_dict"] = cpu_copy(head)
    return result


def load_checkpoint(path):
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True, mmap=True,
    )
    return compact_checkpoint(checkpoint)


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(cpu_copy(checkpoint), temporary)
        temporary.replace(path)
    except BaseException:
        # Only clean up the temporary file created by this save attempt.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Preserve the original save error if cleanup also fails.
        raise


def save_json(value, path):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def save_history(history, path):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def validation_loop(loader, model, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch["labels"]
            logits = model(batch)
            loss = nn.functional.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite validation loss.")
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += batch_size
    if count == 0:
        raise ValueError("Empty validation loader.")
    return {"loss": total_loss / count, "accuracy": correct / count, "n_examples": count}


def resume_training(model, optimizer, loader, validation_loader, state, best_state,
                    max_steps, device, run_dir, config):
    step = int(state["global_steps"])
    if max_steps <= step:
        raise ValueError(f"Target {max_steps} must exceed saved step {step}.")
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise ValueError("Backbone must remain frozen for compact checkpoints.")
    if any(parameter.requires_grad and not name.startswith("classifier.")
           for name, parameter in model.named_parameters()):
        raise ValueError("Only the classification head may be trainable.")
    # last.pt may contain a new best even if the following best.pt write failed.
    if math.isclose(state["validation_metrics"]["loss"], state["best_val_loss"],
                    rel_tol=1e-9, abs_tol=1e-12):
        best_state = state
    if not math.isclose(best_state["validation_metrics"]["loss"], state["best_val_loss"],
                        rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Best checkpoint does not match the saved best loss.")

    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(config, run_dir / "config.json")
    save_checkpoint(state, run_dir / "last.pt")
    save_checkpoint(best_state, run_dir / "best.pt")
    history = [dict(row) for row in state["history"]]
    if history:
        save_history(history, run_dir / "history.csv")
    training_pass = int(state["training_pass"])
    best_loss = float(state["best_val_loss"])
    best_pass = int(state["best_training_pass"])
    print(f"Saving compact checkpoints to: {run_dir}", flush=True)
    print(f"Resuming at step {step}; remaining batches: {max_steps - step}", flush=True)

    while step < max_steps:
        training_pass += 1
        previous_step = step
        model.train()
        model.backbone.eval()
        optimizer.zero_grad()
        for batch in loader:
            if step >= max_steps:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(batch)
            loss = nn.functional.cross_entropy(logits.float(), batch["labels"])
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            print(f"Step {step}/{max_steps}, loss = {loss.item()}", flush=True)
        if step == previous_step:
            raise ValueError("Empty training loader.")

        metrics = validation_loop(validation_loader, model, device)
        improved = metrics["loss"] < best_loss
        if improved:
            best_loss, best_pass = metrics["loss"], training_pass
        history.append({
            "training_pass": training_pass, "global_steps": step,
            "batches_this_pass": step - previous_step,
            "val_loss": metrics["loss"], "val_accuracy": metrics["accuracy"],
            "val_n_examples": metrics["n_examples"], "new_best": improved,
        })
        print(f"Validation: accuracy={100*metrics['accuracy']:.2f}%, "
              f"loss={metrics['loss']:.6f}, n={metrics['n_examples']}", flush=True)

        # Preserve the evaluation record before attempting checkpoint writes.
        save_history(history, run_dir / "history.csv")
        save_json({"global_steps": step, **metrics}, run_dir / "last_validation_metrics.json")
        checkpoint = {
            "checkpoint_format": FORMAT,
            "head_state_dict": cpu_copy(model.classifier.state_dict()),
            "optimizer_state_dict": cpu_copy(optimizer.state_dict()),
            "scaler_state_dict": {},  # This recovery runs in float32 without AMP.
            "global_steps": step, "training_pass": training_pass,
            "validation_metrics": metrics,
            "best_val_loss": best_loss, "best_training_pass": best_pass,
            "history": history, "config": config,
        }
        # Save latest state first, so a later best-checkpoint failure is recoverable.
        save_checkpoint(checkpoint, run_dir / "last.pt")
        if improved:
            save_checkpoint(checkpoint, run_dir / "best.pt")
            print(f"Saved new best checkpoint: loss={best_loss:.6f}", flush=True)
    print(f"Finished at step {step}. Results: {run_dir}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--best-checkpoint", type=Path)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this Python process. Run in your Mac terminal.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python process.")

    source = args.checkpoint.expanduser().resolve()
    best_source = (args.best_checkpoint or source.parent / "best.pt").expanduser().resolve()
    state = load_checkpoint(source)
    if math.isclose(state["validation_metrics"]["loss"], state["best_val_loss"],
                    rel_tol=1e-9, abs_tol=1e-12):
        best_state = cpu_copy(state)
    else:
        best_state = load_checkpoint(best_source)
    config = dict(state["config"])
    if config["precision"] != "float32" or state["scaler_state_dict"]:
        raise ValueError("This recovery expects the original float32/no-AMP experiment.")
    if config["validation_chromosome"] != "chr19":
        raise ValueError("Expected chromosome-19 validation split.")
    for key in ("model_id", "backbone_revision", "task"):
        if config[key] != best_state["config"][key]:
            raise ValueError(f"Best/last checkpoint mismatch: {key}")
    if args.max_steps <= state["global_steps"]:
        raise ValueError("The target must exceed the saved global step.")

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from scripts.audit_dataset import train_dataset, validation_dataset
    from src.data import SpliceDataset, collate_fn
    from src.model import ntv2_classifier

    if len(train_dataset) != config["train_n"] or len(validation_dataset) != config["validation_n"]:
        raise ValueError("Dataset counts differ from the saved full-data experiment.")
    options = {"revision": config["backbone_revision"],
               "trust_remote_code": True, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], **options)
    backbone = AutoModelForMaskedLM.from_pretrained(config["model_id"], **options)
    model = ntv2_classifier(backbone).to(device=args.device, dtype=torch.float32)
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    model.classifier.load_state_dict(state["head_state_dict"], strict=True)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    loader = DataLoader(SpliceDataset(train_dataset), batch_size=config["batch_size"],
                        shuffle=True, collate_fn=lambda batch: collate_fn(batch, tokenizer))
    validation_loader = DataLoader(
        SpliceDataset(validation_dataset), batch_size=config["validation_batch_size"],
        shuffle=False, collate_fn=lambda batch: collate_fn(batch, tokenizer),
    )
    run_name = datetime.now(timezone.utc).strftime("ntv2_head_resumed_%Y%m%d_%H%M%S_%f")
    run_dir = args.out or Path(__file__).resolve().parents[1] / "results" / run_name
    config.update({
        "device": args.device, "precision": "float32", "max_steps": args.max_steps,
        "checkpoint_format": FORMAT, "resumed_from": str(source),
        "resumed_from_step": int(state["global_steps"]),
        "torch_version": str(torch.__version__),
        "resume_note": "Original RNG/shuffle state was not saved; continuation is not an exact replay.",
    })
    print(f"Using device: {args.device}; AMP enabled: False", flush=True)
    resume_training(model, optimizer, loader, validation_loader, state, best_state,
                    args.max_steps, args.device, run_dir, config)


if __name__ == "__main__":
    main()
