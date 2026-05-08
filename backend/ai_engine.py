from sentence_transformers import SentenceTransformer
import numpy as np

# Load BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Metaphor examples (expandable "knowledge base")
METAPHOR_DB = {
    "ARGUMENT IS WAR": {
        "type": "Structural",
        "examples": [
            "He attacked my argument",
            "She defended her point",
            "His claims were weak"
        ]
    },
    "TIME IS MONEY": {
        "type": "Structural",
        "examples": [
            "Don't waste my time",
            "I invested a lot of time",
            "Time is precious"
        ]
    },
    "LIFE IS A JOURNEY": {
        "type": "Structural",
        "examples": [
            "He is on the wrong path",
            "She moved forward in life",
            "Life took a new direction"
        ]
    },
    "HAPPY IS UP": {
        "type": "Orientational",
        "examples": [
            "She is feeling up today",
            "His spirits rose",
            "He is on cloud nine"
        ]
    }
}

# Precompute embeddings
DB_EMBEDDINGS = {}

for metaphor, data in METAPHOR_DB.items():
    DB_EMBEDDINGS[metaphor] = model.encode(data["examples"])


def detect_metaphor(sentence):
    sentence_embedding = model.encode([sentence])[0]

    best_match = None
    best_score = 0

    for metaphor, embeddings in DB_EMBEDDINGS.items():
        for emb in embeddings:
            similarity = np.dot(sentence_embedding, emb) / (
                np.linalg.norm(sentence_embedding) * np.linalg.norm(emb)
            )

            if similarity > best_score:
                best_score = similarity
                best_match = metaphor

    if best_score < 0.55:
        return {
            "metaphor": "NONE",
            "confidence": float(best_score),
            "type": "Literal",
            "explanation": "No strong metaphor detected."
        }

    return {
        "metaphor": best_match,
        "confidence": float(best_score),
        "type": METAPHOR_DB[best_match]["type"],
        "explanation": f"This sentence is similar to examples of '{best_match}' conceptual metaphor."
    }