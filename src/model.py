from transformers import AutoTokenizer, AutoModelForMaskedLM
import os
import torch
from torch import nn
from torch.utils.data import DataLoader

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

class ntv2_classifier(nn.Module):
    def __init__(self, backbone): # in __init__, we define reusable components
        super().__init__()
        self.backbone= backbone
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, 2)

    def forward(self, batch): # in forward, we actually do the data flow.
        torch_outs = self.backbone(
            input_ids = batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True
        ) # get the output/hidden_states from the frozen backbone which will be of shape (batch_size, 101, 768 ). 
        # so this means that the number of sequences equal batch size, each sequence is tokenized using 6-mer tokenizer and the tokenzied length
        # of each seqeunce is 101. and each token has an embedding which is a 1d column vector with 768 dimensions.
                                    
        hidden = torch_outs['hidden_states'][-1]
        mask = batch['attention_mask'].unsqueeze(-1)
        pooling =  (hidden * mask).sum(dim = 1) / mask.sum(dim = 1) # pooling is done in the same way as is done in the ntv2 paper.
        # Pooling is done because the transformer gives us 1 embedding per token, but for the sequence 
        # we need 1 embedding for the whole sequence . so before pooling, the shape of hidden is (batch_size, 101, 768 ). 
        # After pooling, the embedding becomes (batch_size, 768), so one embdding per sequence. sum(dim = 1) means summing 
        # each embedding for each token for the numerator, for the denominator it means adding each mask. We have done mean pooling

        dropped = self.dropout(pooling) # dropout ensures that the model does not overfit and generalizes

        logits = self.classifier(dropped) # finally we get the logits which are the raw outputs of the classifier,
        #there shape will be (batch_size, 2) . 2 probabilities for splice or non splice,
        # which we will normalize and use for output

        return logits


















# Compute the embeddings

# torch_outs = model(
#     tokens_ids,
#     attention_mask=attention_mask,
#     encoder_attention_mask=attention_mask,
#     output_hidden_states=True
# )


# Compute sequences embeddings
# embeddings = torch_outs['hidden_states'][-1].detach().numpy()
# print(f"Embeddings shape: {embeddings.shape}")
# print(f"Embeddings per token: {embeddings}")

# Add embed dimension axis
# attention_mask = torch.unsqueeze(attention_mask, dim=-1)

# Compute mean embeddings per sequence
# mean_sequence_embeddings = torch.sum(attention_mask*embeddings, axis=-2)/torch.sum(attention_mask, axis=1)
# print(f"Mean sequence embeddings: {mean_sequence_embeddings}")
