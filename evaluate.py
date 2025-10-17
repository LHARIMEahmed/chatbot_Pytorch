import torch
import json
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from neural_model import ChatbotModel
from nltk_utils import tokenize, bag_of_words
from embeddings_utils import sentence_to_vector
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report

# --- Load intents and model ---
with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

data = torch.load("data.pth", map_location=torch.device("cpu"))
input_size = data["input_size"]
hidden_size = data["hidden_size"]
num_layers = data["num_layers"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]

model = ChatbotModel(input_size, hidden_size, num_layers, output_size)
model.load_state_dict(data["model_state"])
model.eval()

# --- Prepare dataset (all patterns) ---
X_data = []
y_data = []
patterns_list = []

for intent in intents["intents"]:
    tag = intent["tag"]
    for pattern in intent["patterns"]:
        tokens = tokenize(pattern)
        bow = bag_of_words(tokens, all_words)
        X_data.append(bow)
        y_data.append(tags.index(tag))
        patterns_list.append((pattern, tag))

# Convert to tensor efficiently
X_data = torch.tensor(np.array(X_data), dtype=torch.float32)
y_data = torch.tensor(y_data, dtype=torch.long)

dataset = TensorDataset(X_data, y_data)
loader = DataLoader(dataset, batch_size=16)

# --- LSTM Evaluation ---
all_preds, all_labels = [], []

with torch.no_grad():
    for X_batch, y_batch in loader:
        outputs = model(X_batch)
        predicted = torch.argmax(outputs, dim=1)
        all_preds.extend(predicted.numpy())
        all_labels.extend(y_batch.numpy())

unique_labels = sorted(list(set(all_labels)))
label_names = [tags[i] for i in unique_labels]

print("=== LSTM Classifier Report (all patterns) ===")
print(classification_report(
    all_labels,
    all_preds,
    labels=unique_labels,
    target_names=label_names,
    zero_division=0
))

# --- Embeddings similarity evaluation ---
def get_intent_by_similarity(user_msg, intents, threshold=0.65):
    user_vec = sentence_to_vector(user_msg)
    best_score = 0
    best_tag = "unknown"
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            pattern_vec = sentence_to_vector(pattern)
            score = cosine_similarity([user_vec], [pattern_vec])[0][0]
            if score > best_score:
                best_score = score
                best_tag = intent["tag"]
    return best_tag if best_score > threshold else "unknown"

# Evaluate embeddings on all patterns
correct = 0
total = len(patterns_list)

for pattern, true_tag in patterns_list:
    pred_tag = get_intent_by_similarity(pattern, intents)
    if pred_tag == true_tag:
        correct += 1

print(f"\nEmbeddings similarity accuracy on all patterns: {correct/total*100:.2f}%")
