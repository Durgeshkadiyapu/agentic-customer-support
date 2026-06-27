"""
Tasks 7, 8, 9: Memory + Human-in-the-Loop + Supervisor
========================================================

LangGraph 1.2.x changes in this file:
  - Removed SqliteSaver / get_checkpointer() — checkpointer now lives in graph.py
    (MemorySaver is passed in there; no import needed here)
  - Everything else (SQLite for customer history, HITL logic, supervisor) unchanged
"""

import sqlite3
from models.llm import llm
from langchain_core.messages import HumanMessage, SystemMessage
from state import SupportState


# =============================================================================
# TASK 7: SQLite Memory — customer interaction history
# =============================================================================

DB_PATH = "memory.db"


def init_memory_db():
    """
    Creates the customer_interactions table if it doesn't exist.
    This is OUR custom SQLite table for storing conversation history.
    It is separate from LangGraph's internal checkpointer database.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customer_interactions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            intent      TEXT,
            timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print(f"[Memory] SQLite database ready at: {DB_PATH}")


def save_interaction(customer_id: str, role: str, content: str, intent: str = None):
    """Saves one message (user or assistant) to the SQLite DB."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO customer_interactions (customer_id, role, content, intent)
        VALUES (?, ?, ?, ?)
    """, (customer_id, role, content, intent))
    conn.commit()
    conn.close()


def load_customer_history(customer_id: str, limit: int = 10) -> list:
    """
    Retrieves the last `limit` messages for a customer, oldest first.
    Returns a list of dicts: [{"role": "user", "content": "..."}, ...]
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT role, content, intent, timestamp
        FROM customer_interactions
        WHERE customer_id = ?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (customer_id, limit))
    rows = cursor.fetchall()
    conn.close()

    history = [
        {"role": r[0], "content": r[1], "intent": r[2], "timestamp": r[3]}
        for r in reversed(rows)  # reverse so oldest comes first
    ]
    print(f"[Memory] Loaded {len(history)} messages for customer: {customer_id}")
    return history


# LangGraph nodes for memory ─────────────────────────────────────────────────

def memory_load_node(state: SupportState) -> dict:
    """
    First node in the graph.
    Loads customer's past conversations from SQLite so all downstream
    nodes (intent classifier, agents) can see conversation context.
    """
    customer_id = state.get("customer_id", "anonymous")
    history = load_customer_history(customer_id)

    # Try to extract name from history if not already set
    customer_name = state.get("customer_name")
    if not customer_name:
        for msg in history:
            if "my name is" in msg["content"].lower():
                words = msg["content"].lower().split("my name is")
                if len(words) > 1:
                    customer_name = words[1].strip().split()[0].title()
                    break

    return {
        "conversation_history": history,
        "customer_name": customer_name,
    }


def memory_save_node(state: SupportState) -> dict:
    """
    Last node before END.
    Persists the customer's query and the final response to SQLite.
    """
    customer_id = state.get("customer_id", "anonymous")

    save_interaction(
        customer_id=customer_id,
        role="user",
        content=state["query"],
        intent=state.get("intent"),
    )

    final_response = state.get("final_response", "")
    if final_response:
        save_interaction(
            customer_id=customer_id,
            role="assistant",
            content=final_response,
            intent=state.get("intent"),
        )

    print(f"[Memory] Interaction saved for customer: {customer_id}")
    return {}


# Initialize DB on import
init_memory_db()


# =============================================================================
# TASK 8: Human-in-the-Loop
# =============================================================================

def human_approval_node(state: SupportState) -> dict:
    """
    HITL approval node.

    HOW IT WORKS IN LangGraph 1.2.x:
    ---------------------------------
    graph.compile(interrupt_before=["human_approval_node"]) tells LangGraph
    to PAUSE before running this node and return control to the caller.

    The demo code then:
      1. Shows the billing agent's draft to a human
      2. Gets approve/reject input
      3. Calls app.update_state(config, {"approval_status": "approved"})
      4. Calls app.invoke(None, config=config) to RESUME

    When the graph resumes, THIS function finally executes with the
    updated approval_status in state.
    """
    approval_status = state.get("approval_status", "pending")

    if approval_status == "approved":
        print("[HITL] ✅ Request APPROVED by human supervisor")
        return {"approval_status": "approved"}

    elif approval_status == "rejected":
        print("[HITL] ❌ Request REJECTED by human supervisor")
        rejection_msg = (
            "Thank you for contacting ABC Technologies. "
            "After careful review, we are unable to process this request at this time. "
            "A member of our billing team will contact you within 2 business days "
            "to discuss your options. We apologize for any inconvenience."
        )
        return {"approval_status": "rejected", "agent_response": rejection_msg}

    else:
        # Still pending — this branch runs when the graph first hits the pause
        print("[HITL] ⏳ Awaiting human approval...")
        return {"approval_status": "pending"}


def should_require_approval(state: SupportState) -> str:
    """
    Conditional edge function called after billing_agent_node.
    Returns the name of the next node to go to.
    """
    if state.get("requires_approval"):
        print("[Router] High-risk billing request → human_approval_node")
        return "human_approval_node"
    print("[Router] Standard billing request → supervisor_node")
    return "supervisor_node"

def supervisor_node(state: SupportState) -> dict:
    """
    Quality-control layer. Runs after every department agent.
    Reviews the draft response against the original query and produces
    the final, polished, customer-facing message.
    """
    draft_response = state.get("agent_response", "")
    query = state["query"]
    context = state.get("context", [])
    intent = state.get("intent", "general")
    approval_status = state.get("approval_status")

    context_text = "\n\n".join(context[:2]) if context else ""

    approval_note = ""
    if approval_status == "approved":
        approval_note = "Note: This response was approved by a human supervisor."
    elif approval_status == "rejected":
        approval_note = "Note: This request was rejected. Ensure the response is empathetic."

    system_prompt = f"""You are the Response Supervisor at ABC Technologies Customer Support.

Review the draft response below and produce a final, improved version.

CUSTOMER QUERY: {query}
INTENT: {intent}
{approval_note}

KNOWLEDGE BASE CONTEXT:
{context_text}

YOUR CHECKLIST:
✓ Directly answers the customer's question
✓ Professional but warm and human tone
✓ No false promises
✓ Accurate — based on the knowledge base above
✓ Concise (under 200 words)
✓ Ends with an offer to help further

Output ONLY the final customer-facing message. No preamble."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Draft to review:\n\n{draft_response}"),
    ]

    response = llm.invoke(messages)
    print("[Supervisor] Response reviewed and finalized")

    return {
        "final_response": response.content,
        "supervisor_notes": "Reviewed by AI supervisor",
    }

