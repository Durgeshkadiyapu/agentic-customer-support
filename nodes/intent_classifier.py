
from langchain_core.messages import HumanMessage, SystemMessage
from state import SupportState
from models.llm import llm

def intent_classification_node(state: SupportState) -> dict:
    """
    Reads state.query, classifies it, and writes state.intent.
    
    Why temperature=0?
    ------------------
    Classification needs to be DETERMINISTIC. We don't want creative
    answers here — "billing" should always be "billing", not sometimes
    "payment" or "financial". Temperature=0 means the LLM picks the
    highest-probability token every time.
    """
    
    query = state["query"]
    conversation_history = state.get("conversation_history", [])
    
    # Build a history summary to help with context-dependent queries
    # e.g. "what was my previous issue?" needs history to classify correctly
    history_text = ""
    if conversation_history:
        recent = conversation_history[-3:]  # last 3 exchanges
        history_text = "\n".join([
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in recent
        ])
        history_text = f"\n\nRecent conversation history:\n{history_text}"
    
    system_prompt = """You are an intent classifier for ABC Technologies customer support.

Classify the customer query into EXACTLY ONE of these categories:
- sales          : Questions about pricing, subscription plans, product features, demo requests
- technical      : App errors, crashes, login issues, installation problems, configuration
- billing        : Invoice requests, payment issues, refund requests, subscription cancellation
- account        : Password reset, profile updates, account activation, deactivation, closure
- memory_recall  : Customer asking about their previous interactions or past issues

Rules:
1. Respond with ONLY the category word — no explanation, no punctuation
2. If billing AND refund/cancellation/closure → still classify as "billing"
3. If the customer references "my previous issue" or "last time" → "memory_recall"
4. When unsure between two categories, pick the more specific one

Examples:
Query: "What are your pricing plans?" → sales
Query: "My app crashes when uploading" → technical  
Query: "I need a refund" → billing
Query: "Reset my password" → account
Query: "What was my last complaint?" → memory_recall
"""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Customer query: {query}{history_text}")
    ]
    
    response = llm.invoke(messages)
    intent = response.content.strip().lower()
    
    # Safety net: if LLM returns something unexpected, default to "sales"
    valid_intents = {"sales", "technical", "billing", "account", "memory_recall"}
    if intent not in valid_intents:
        intent = "sales"
    
    print(f"[Intent Classifier] Query: '{query[:50]}...' → Intent: {intent}")
    
    return {"intent": intent}
