import torch
from F_data_sampling_sliding_window import create_dataloader_v1

with open("./assets/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

torch.manual_seed(123)

vocab_size = 50257
output_dim = 256

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

# NOTE: Instantiate data loader

max_length = 4

dataloader = create_dataloader_v1(
    raw_text,
    batch_size=8,
    max_length=max_length,
    stride=max_length,
    shuffle=False
)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)

print("Token IDs:\n", inputs)
print("\nInputs shape:\n", inputs.shape)

# NOTE: Create token embedding

token_embeddings = token_embedding_layer(inputs)

print("\nToken embeddings shape:\n", token_embeddings.shape)

# NOTE: Create absolute embedding

context_length = max_length

pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))

print("\nPos embeddings shape:\n", pos_embeddings.shape)

# NOTE: Add token to position

input_embeddings = token_embeddings + pos_embeddings

print("\nInput embeddings shape:\n", input_embeddings.shape)
