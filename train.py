import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from nltk_utils import tokenize, bag_of_words
from neural_model import ChatbotModel
from embeddings_utils import sentence_to_vector
import numpy as np

# --- Charger intents ---
with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

# --- Préparer les données ---
all_words = []
tags = []
xy = []

for intent in intents["intents"]:
    tag = intent["tag"]
    tags.append(tag)
    for pattern in intent["patterns"]:
        tokens = tokenize(pattern)
        all_words.extend(tokens)
        xy.append((tokens, tag))

# Supprimer doublons
all_words = sorted(set(all_words))
tags = sorted(set(tags))

# --- Dataset PyTorch ---
class ChatDataset(Dataset):
    def __init__(self, xy, all_words, tags):
        self.n_samples = len(xy)
        self.X_data = []
        self.y_data = []
        self.all_words = all_words
        self.tags = tags

        for tokens, tag in xy:
            # BoW
            bow = bag_of_words(tokens, all_words)
            self.X_data.append(bow)
            self.y_data.append(tags.index(tag))

        self.X_data = torch.tensor(self.X_data, dtype=torch.float32)
        self.y_data = torch.tensor(self.y_data, dtype=torch.long)

    def __getitem__(self, index):
        return self.X_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples

# --- Hyperparamètres ---
input_size = len(all_words)
hidden_size = 128
output_size = len(tags)
num_layers = 1
learning_rate = 0.001
batch_size = 16
num_epochs = 500

# --- Dataset & DataLoader ---
dataset = ChatDataset(xy, all_words, tags)
train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=0)

# --- Modèle, perte, optimizer ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChatbotModel(input_size, hidden_size, num_layers, output_size).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- Boucle d’entraînement ---
for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

print(f"Training finished. Final loss: {loss.item():.4f}")

# --- Sauvegarde du modèle ---
data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "num_layers": num_layers,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags
}

FILE = "data.pth"
torch.save(data, FILE)
print(f"Model saved to {FILE}")
