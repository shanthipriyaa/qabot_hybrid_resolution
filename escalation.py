from pydantic import BaseModel
from typing import List, Optional
import json, os, re, uuid, datetime

# -------- Data Contracts --------

class PolicySignals(BaseModel):
    sentiment_label: str          # POSITIVE | NEGATIVE | NEUTRAL
    sentiment_score: float        # probability of that label
    topk_similarities: List[float] = []
    coverage_ratio: float = 0.0   # chars overlap heuristic
    explicit_agent_intent: bool = False
    llm_latency_ms: int = 0
    llm_empty_or_generic: bool = False
    user_retries_in_session: int = 0

class EscalationDecision(BaseModel):
    should_escalate: bool
    reasons: List[str]
    severity: str                 # LOW | MEDIUM | HIGH
    suggested_channel: str        # chat | ticket | phone

class EscalationEvent(BaseModel):
    conv_id: str
    user_id: Optional[str] = None
    last_user_msg: str
    bot_answer: str
    signals: PolicySignals
    decision: EscalationDecision
    agent_summary: str
    attachments: List[str] = []
    created_at: str = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    event_id: str = str(uuid.uuid4())

# -------- Utility Heuristics --------

GENERIC_PATTERNS = [
    r"\bi don'?t know\b",
    r"\bi cannot assist\b",
    r"\bnot available\b",
    r"\bi can'?t help\b",
    r"\bno (?:data|information)\b",
    r"\btry again later\b",
]

INTENT_RE = re.compile(
    r"(human|agent|escalate|supervisor|call me|real person|complain|not helpful)",
    re.I
)

def is_generic(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in GENERIC_PATTERNS)

def detect_explicit_intent(user_text: str) -> bool:
    if not user_text:
        return False
    return bool(INTENT_RE.search(user_text))

def estimate_coverage(answer: str, context: str) -> float:
    """Simple coverage heuristic: fraction of answer chars contained in context (clipped)."""
    if not answer or not context:
        return 0.0
    ans = answer.lower()
    ctx = context.lower()
    overlap = sum(1 for ch in ans if ch in ctx)
    return max(0.0, min(1.0, overlap / max(1, len(ans))))

# -------- Policy --------

def escalation_policy(sig: PolicySignals) -> EscalationDecision:
    reasons = []
    NEG_STRONG = (sig.sentiment_label == "NEGATIVE" and sig.sentiment_score >= 0.85)
    LOW_RETR = (max(sig.topk_similarities or [0.0]) < 0.60)
    FLAT_RETR = (len(sig.topk_similarities) >= 3 and (sig.topk_similarities[0] - sig.topk_similarities[-1]) < 0.05)
    LOW_COVER = (sig.coverage_ratio < 0.15)
    GENERIC = sig.llm_empty_or_generic
    INTENT = sig.explicit_agent_intent
    RETRY = (sig.user_retries_in_session >= 2)

    if INTENT: reasons.append("user_requested_human")
    if NEG_STRONG: reasons.append("strong_negative_sentiment")
    if LOW_RETR or FLAT_RETR: reasons.append("low_or_flat_retrieval")
    if LOW_COVER: reasons.append("low_grounding_coverage")
    if GENERIC: reasons.append("generic_or_empty_answer")
    if RETRY: reasons.append("multiple_retries")

    sev_score = 0
    sev_score += 2 if NEG_STRONG else 0
    sev_score += 2 if INTENT else 0
    sev_score += 1 if (LOW_RETR or FLAT_RETR) else 0
    sev_score += 1 if LOW_COVER else 0
    sev_score += 1 if GENERIC else 0
    sev_score += 1 if RETRY else 0

    severity = "HIGH" if sev_score >= 4 else "MEDIUM" if sev_score >= 2 else "LOW"
    
    # 🔑 Hybrid resolution change:
    # Only escalate if severity is HIGH (critical cases)
    should_escalate = (severity == "HIGH")

    return EscalationDecision(
        should_escalate=should_escalate,
        reasons=reasons or ["no_trigger"],
        severity=severity,
        suggested_channel="ticket" if severity == "HIGH" else "chat"
    )

# -------- Routing --------

def route_to_queue(event: EscalationEvent, out_dir: str = "./escalations") -> str:
    """
    Persist escalation event to a JSONL log and return a "ticket" path.
    This avoids extra infra/deps—can be swapped for Redis/Zendesk later.
    """
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "escalations.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event.model_dump(), ensure_ascii=False) + "\n")
    # Also write individual ticket for easy linking
    ticket_path = os.path.join(out_dir, f"ticket_{event.event_id}.json")
    with open(ticket_path, "w", encoding="utf-8") as f:
        json.dump(event.model_dump(), f, ensure_ascii=False, indent=2)
    return ticket_path
