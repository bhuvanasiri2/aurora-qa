# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
import requests
import torch

app = FastAPI()

# --- HOME ENDPOINT ---
@app.get("/")
def home():
    return {"message": "Aurora Question Answering API is running!"}

# --- FETCH SAMPLE DATA ENDPOINT ---
@app.get("/data")
def get_messages():
    try:
        # Fetch data from Aurora API
        url = "https://november7-730026606190.europe-west1.run.app/messages"
        response = requests.get(url)

        if response.status_code != 200:
            return {"error": f"Failed to fetch data. Status code: {response.status_code}"}

        # Convert API response to JSON
        data = response.json()

        # Adjust based on API structure
        if isinstance(data, dict) and "messages" in data:
            messages = data["messages"]
        elif isinstance(data, dict) and "items" in data:
            messages = data["items"]
        else:
            messages = data

        # Show only first 3 messages for testing
        sample = messages[0:3] if isinstance(messages, list) else [messages]
        return {"sample_data": sample}

    except Exception as e:
        return {"error": str(e)}


# --- QUESTION ANSWERING ENDPOINT ---
class Question(BaseModel):
    query: str


# Load model (only once)
model = SentenceTransformer("all-MiniLM-L6-v2")


@app.post("/ask")
def ask_question(question: Question):
    """
    Takes a user question, finds the most relevant message, and returns it.
    """
    try:
        # Fetch Aurora messages again
        url = "https://november7-730026606190.europe-west1.run.app/messages"
        response = requests.get(url)
        data = response.json()

        # Adjust based on API structure
        if isinstance(data, dict) and "messages" in data:
            messages = data["messages"]
        elif isinstance(data, dict) and "items" in data:
            messages = data["items"]
        else:
            messages = data

        if not isinstance(messages, list):
            return {"error": "Unexpected API format."}

        # Extract only text content
        corpus = [m.get("message", "") for m in messages if "message" in m]

        # Encode corpus and question
        corpus_embeddings = model.encode(corpus, convert_to_tensor=True)
        query_embedding = model.encode(question.query, convert_to_tensor=True)

        # Compute cosine similarities
        cosine_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]

        # Find best match
        best_match_idx = torch.argmax(cosine_scores).item()
        best_match_score = cosine_scores[best_match_idx].item()
        best_message = messages[best_match_idx]

        return {
            "query": question.query,
            "best_match": {
                "user": best_message.get("user_name", "Unknown"),
                "message": best_message.get("message", "No message found"),
                "timestamp": best_message.get("timestamp", "N/A"),
            },
            "confidence": round(float(best_match_score), 3)
        }

    except Exception as e:
        return {"error": str(e)}
