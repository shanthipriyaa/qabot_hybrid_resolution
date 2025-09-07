
from fastapi import FastAPI, Body
from pydantic import BaseModel
import requests
import chromadb
import uuid
import datetime
import os
import traceback
import torch
import warnings
from typing import Dict

# Suppress transformers FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.tokenization_utils_base")

from dotenv import load_dotenv
load_dotenv()

try:
    from sentence_transformers import SentenceTransformer
    from transformers import pipeline
    import ollama
except ImportError as e:
    print(f"Import error: {e}")
    raise

from escalation import (
    PolicySignals, EscalationDecision, EscalationEvent,
    route_to_queue, detect_explicit_intent, estimate_coverage, is_generic, escalation_policy
)

app = FastAPI()

_RETRY_COUNTS = {}

def get_retry_count(conv_id: str) -> int:
    return int(_RETRY_COUNTS.get(conv_id, 0))

def bump_retry_count(conv_id: str):
    _RETRY_COUNTS[conv_id] = get_retry_count(conv_id) + 1

cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="support_kb", metadata={"hnsw:space": "cosine"})
embedder = SentenceTransformer('all-mpnet-base-v2', device=device)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=0 if cuda_available else -1
)

class Query(BaseModel):
    message: str
    conversation_id: str = str(uuid.uuid4())
    history: list = []

def query_ollama(prompt, model="llama3.2"):
    try:
        os.environ["OLLAMA_HOST"] = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful customer support agent."},
                {"role": "user", "content": prompt}
            ]
        )
        return response['message']['content']
    except Exception as e:
        print(f"Ollama error: {str(e)}")
        return None

def query_perplexity(prompt, api_key=None):
    if api_key is None:
        api_key = os.getenv("PERPLEXITY_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = requests.post(
            "https://api.perplexity.ai/chat/completions",
            headers=headers,
            json={"model": "sonar-pro","messages": [{"role": "user", "content": prompt}],"max_tokens": 512},
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Perplexity error: {e}")
    return None

# --- Hybrid Resolution ---
AGENT_QUEUE: Dict[str, dict] = {}
AGENT_RESPONSES: Dict[str, dict] = {}

@app.get("/agent_queue")
async def get_agent_queue():
    return {"tickets": list(AGENT_QUEUE.values())}

@app.get("/agent_responses")
async def get_agent_responses():
    return AGENT_RESPONSES

@app.post("/clear_agent_response")
async def clear_agent_response(conv_id: str = Body(..., embed=True)):
    AGENT_RESPONSES.pop(conv_id, None)
    return {"status": "cleared"}

@app.post("/agent_respond/{conv_id}")
async def agent_respond(conv_id: str, response: str = Body(..., embed=True)):
    if conv_id not in AGENT_QUEUE:
        return {"status": "error", "msg": "No active escalation"}
    AGENT_RESPONSES[conv_id] = {
        "conv_id": conv_id,
        "agent_response": response,
        "timestamp": datetime.datetime.utcnow().isoformat()
    }
    AGENT_QUEUE.pop(conv_id, None)
    return {"status": "ok"}

@app.post("/handle_query")
async def handle_query(query: Query = Body(...)):
    try:
        query_emb = embedder.encode([query.message], convert_to_tensor=False).tolist()[0]
        results = collection.query(query_embeddings=[query_emb], n_results=5, include=["documents","distances","metadatas"])
        context = "\n".join(results['documents'][0]) if results['documents'] else ""
        distances = results['distances'][0] if results['distances'] else []
        metadatas = results['metadatas'][0] if results['metadatas'] else []
        max_similarity = 1 - min(distances, default=1.0)
        topk_sims = [1 - d for d in distances]

        prompt = f"Context:\\n{context}\\nQuery: {query.message}\\nHistory: {query.history}"
        answer = query_ollama(prompt)
        source = "Ollama" if answer else None
        if not answer:
            answer = query_perplexity(prompt)
            source = "Perplexity" if answer else None
        if not answer:
            answer = "Unable to generate a response."
            source = "None"
        if max_similarity < 0.3:
            answer = "Information not available in the knowledge base."

        sentiment = sentiment_pipeline(query.message)[0]
        coverage = estimate_coverage(answer or "", context or "")
        explicit_intent = detect_explicit_intent(query.message or "")
        llm_generic = is_generic(answer or "")

        bump_retry_count(query.conversation_id)
        signals = PolicySignals(
            sentiment_label=sentiment['label'],
            sentiment_score=float(sentiment['score']),
            topk_similarities=topk_sims,
            coverage_ratio=float(coverage),
            explicit_agent_intent=bool(explicit_intent),
            llm_latency_ms=0,
            llm_empty_or_generic=bool(llm_generic),
            user_retries_in_session=get_retry_count(query.conversation_id)
        )
        decision = escalation_policy(signals)
        escalation = None
        ticket_path = None

        if decision.should_escalate:
            agent_summary = f"User: {query.message}\\nAnswer: {answer[:400]}\\nSignals: {signals.model_dump()}"
            event = EscalationEvent(
                conv_id=query.conversation_id,
                last_user_msg=query.message,
                bot_answer=answer or "",
                signals=signals,
                decision=decision,
                agent_summary=agent_summary
            )
            ticket_path = route_to_queue(event)
            AGENT_QUEUE[query.conversation_id] = {
                "conv_id": query.conversation_id,
                "ticket": ticket_path,
                "summary": agent_summary,
                "severity": decision.severity,
                "reasons": decision.reasons,
                "user_msg": query.message,
                "bot_answer": answer
            }
            escalation = {"status":"escalated","severity":decision.severity,"reasons":decision.reasons,"ticket":ticket_path}
        else:
            escalation = {"status":"not_escalated","severity":decision.severity,"reasons":decision.reasons}

        return {"answer": answer,"escalation": escalation,"sentiment": sentiment['label'],"source": source}
    except Exception as e:
        print(f"Server error: {str(e)}")
        return {"answer": "Server error","escalation": None,"sentiment": "NEUTRAL","source":"None"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
