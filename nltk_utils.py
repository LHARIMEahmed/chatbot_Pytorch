import nltk
import numpy as np
import string
import re
import unicodedata
import importlib.util

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem.snowball import FrenchStemmer
from nltk.tokenize import word_tokenize

# Download data if not already done
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

lemmatizer = WordNetLemmatizer()
french_stemmer = FrenchStemmer()

stop_words_en = set(stopwords.words("english"))
stop_words_fr = set(stopwords.words("french"))
punctuations = set(string.punctuation)

# Optional: load spaCy for semantic embeddings
use_spacy = importlib.util.find_spec("spacy") is not None
if use_spacy:
    import spacy
    nlp_en = spacy.load("en_core_web_md", disable=["ner", "parser"])
    nlp_fr = spacy.load("fr_core_news_md", disable=["ner", "parser"])


# ---- Utility Functions ----

def remove_accents(text):
    """Normalize accented characters."""
    return ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )


def clean_text(text):
    """Lowercase, remove accents and special characters."""
    text = text.lower()
    text = remove_accents(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", "", text)
    return text.strip()


def tokenize(sentence):
    """Tokenize and clean sentence."""
    sentence = clean_text(sentence)
    return word_tokenize(sentence)


def detect_language(tokens):
    """Detect language roughly based on word distribution."""
    fr_common = {"le", "la", "les", "un", "une", "de", "et", "je", "vous", "nous", "est", "pour"}
    fr_count = sum(1 for t in tokens if t in fr_common)
    return "fr" if fr_count > len(tokens) / 4 else "en"


def preprocess(sentence):
    """
    Automatically preprocess a sentence:
    - Detect language
    - Clean, tokenize
    - Lemmatize or stem
    - Remove stopwords
    """
    tokens = tokenize(sentence)
    lang = detect_language(tokens)
    processed = []

    for word in tokens:
        if lang == "en":
            if word not in stop_words_en and word not in punctuations:
                lemma = lemmatizer.lemmatize(word)
                processed.append(lemma)
        else:
            if word not in stop_words_fr and word not in punctuations:
                stem = french_stemmer.stem(word)
                processed.append(stem)
    return processed, lang


def bag_of_words(tokens, vocab):
    """Classic bag-of-words vector."""
    tokens = [t.lower() for t in tokens]
    bag = np.zeros(len(vocab), dtype=np.float32)
    for idx, w in enumerate(vocab):
        if w in tokens:
            bag[idx] = 1.0
    return bag


def semantic_vector(sentence, lang="auto"):
    """
    Return semantic vector using spaCy if available,
    else fallback to bag-of-words representation.
    """
    if not use_spacy:
        return None  # fallback handled externally

    if lang == "auto":
        tokens = tokenize(sentence)
        lang = detect_language(tokens)

    model = nlp_fr if lang == "fr" else nlp_en
    doc = model(sentence)
    return doc.vector


def sentence_to_vector(sentence, vocab=None):
    """
    Fully automatic conversion:
    1. Detect language
    2. Preprocess
    3. Return semantic or bag-of-words vector
    """
    tokens, lang = preprocess(sentence)
    if use_spacy:
        vec = semantic_vector(sentence, lang)
        if vec is not None:
            return vec  # semantic representation
    if vocab is not None:
        return bag_of_words(tokens, vocab)
    return tokens  # fallback
