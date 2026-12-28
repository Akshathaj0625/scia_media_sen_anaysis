from transformers import AutoTokenizer, AutoModel
import torch

# MuRIL model
MODEL_NAME = "google/muril-base-cased"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model
model = AutoModel.from_pretrained(MODEL_NAME)

text = "ಕನ್ನಡ ಭಾಷೆ ತುಂಬಾ ಸುಂದರವಾಗಿದೆ"

# Tokenize
inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

# Get embeddings
with torch.no_grad():
    outputs = model(**inputs)

# CLS embedding
embedding = outputs.last_hidden_state[:, 0, :]

print("Embedding shape:", embedding.shape)