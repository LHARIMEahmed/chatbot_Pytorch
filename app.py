from flask import Flask, render_template, request, jsonify
import torch
import json
import random
import numpy as np
from nltk_utils import tokenize, bag_of_words
from neural_model import ChatbotModel
from embeddings_utils import sentence_to_vector
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# --- Charger le modèle ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = torch.load("data.pth", map_location=device)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
num_layers = data["num_layers"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]

model = ChatbotModel(input_size, hidden_size, num_layers, output_size).to(device)
model.load_state_dict(data["model_state"])
model.eval()

with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

# --- Endpoint home ---
@app.route("/")
def home():
    return render_template("chat.html")

# --- Fonction pour prédire intent par similarité cosine ---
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

# --- Endpoint chat ---
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data_json = request.get_json(force=True)
        msg = data_json.get("message", "").strip()
    except:
        return jsonify({"response": "Erreur: impossible de lire le message."})

    if not msg:
        return jsonify({"response": "Veuillez entrer un message."})

    # --- Prédiction par LSTM ---
    sentence_tokens = tokenize(msg)
    X = bag_of_words(sentence_tokens, all_words)
    X = torch.from_numpy(np.array(X)).float().unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(X)
        probs = torch.softmax(output, dim=1)
        predicted_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_idx].item()

    if confidence < 0.7:
        # utiliser embeddings si faible confiance
        tag = get_intent_by_similarity(msg, intents)
    else:
        tag = tags[predicted_idx]

    # --- Sélection réponse ---
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            response = random.choice(intent["responses"])
            break
    else:
        response = "Je suis désolé, je n'ai pas compris votre demande."

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
