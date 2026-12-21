from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
from datasets import load_dataset
from audit_dataset import train_dataset, validation_dataset, test_dataset
import torch


# Import the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", trust_remote_code=True)

# Choose the length to which the input sequences are padded. By default, the 
# model max length is chosen, but feel free to decrease it as the time taken to 
# obtain the embeddings increases significantly with it.
max_length = tokenizer.model_max_length

# print(max_length)

# Create a dummy dna sequence and tokenize it
sequences = ["ATTCCGATTCCGATTCCG", "ATTTCTCTCTCTCTCTGAGATCGATCGATCGAT"]
tokens_ids = tokenizer.batch_encode_plus(sequences, return_tensors="pt", padding="max_length", max_length = max_length)["input_ids"]

# attention_mask = tokens_ids != tokenizer.pad_token_id

sequence = train_dataset["sequence"][1]

tokens = tokenizer(
    sequence,
    return_tensors="pt"
)

outputs = model(**tokens, output_hidden_states = True)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(trainable_params)

print(total_params)

# print(type(outputs))
# print(outputs)
# print(outputs.hidden_states[-1].shape)
# print(outputs.hidden_states[-1])
# print(tokens.keys())
# print(tokens["input_ids"])
# print(tokens["input_ids"].shape)
# print(tokens["attention_mask"])
# print(tokens["attention_mask"].shape)
# print(tokenizer.convert_ids_to_tokens(tokens["input_ids"][0]))
# print(tokenizer.special_tokens_map)
# print(tokenizer.all_special_tokens)
# print(tokenizer.all_special_ids)