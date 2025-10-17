import spacy

# Charger le modèle spaCy
nlp = spacy.load("en_core_web_md")  # ou fr_core_news_md pour français

def sentence_to_vector(sentence):
    doc = nlp(sentence)
    return doc.vector
