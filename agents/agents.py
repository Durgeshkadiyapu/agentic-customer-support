from langchain_core.messages import HumanMessage, SystemMessage
from state import SupportState
from models.llm import llm

def route_by_intent(state: SupportState) -> str:
    """
    This function is used by LangGraph's add_conditional_edges().
    It returns the NAME of the next node to execute.
    
    The mapping is:
        intent value  →  node name in the graph
    
    LangGraph calls this after every execution of the intent_classification_node
    and uses the returned string to decide what runs next.
    """
    intent = state.get("intent", "sales")
    
    routing_map = {
        "sales":         "sales_agent",
        "technical":     "technical_agent",
        "billing":       "billing_agent",
        "account":       "account_agent",
        "memory_recall": "memory_recall_agent",
    }
    
    next_node = routing_map.get(intent, "sales_agent")
    print(f"[Router] Intent '{intent}' → routing to '{next_node}'")
    return next_node


def _build_agent_prompt(department: str, role_description: str, context: list, 
                         query: str, history: list) -> list:
    """
    Helper to build the messages list for any department agent.
    All agents share the same structure — only the system prompt differs.
    """
    # Format RAG context (documents retrieved for this query)
    context_text = "\n\n".join(context) if context else "No relevant documents found."
    
    # Format recent conversation history
    history_text = ""
    if history:
        recent = history[-5:]
        history_text = "\n".join([
            f"{msg['role'].upper()}: {msg['content']}" for msg in recent
        ])
        history_text = f"\n\nCustomer history:\n{history_text}"
    
    system_prompt = f"""You are the {department} Support Agent at ABC Technologies.

{role_description}

RELEVANT COMPANY INFORMATION:
{context_text}
{history_text}

Guidelines:
- Be professional, empathetic, and solution-focused
- Use ONLY the information provided above — do not invent facts
- If you cannot find the answer in the provided context, say so honestly
- Keep responses clear and under 200 words
- Always end with: "Is there anything else I can help you with?"
"""
    
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=query)
    ]


# -----------------------------------------------------------------------------
# Sales Agent
# -----------------------------------------------------------------------------

def sales_agent_node(state: SupportState) -> dict:
    """
    Handles: Product information, subscription plans, pricing queries.
    Knowledge base: Pricing Guide document.
    """
    messages = _build_agent_prompt(
        department="Sales",
        role_description="""You help customers understand our products and pricing.
You can explain subscription tiers, features included in each plan,
and help customers choose the right plan for their needs.""",
        context=state.get("context", []),
        query=state["query"],
        history=state.get("conversation_history", [])
    )
    
    response = llm.invoke(messages)
    print(f"[Sales Agent] Generated response for: '{state['query'][:40]}...'")
    
    return {
        "agent_response": response.content,
        "requires_approval": False  # Sales queries never need approval
    }


# -----------------------------------------------------------------------------
# Technical Support Agent
# -----------------------------------------------------------------------------

def technical_agent_node(state: SupportState) -> dict:
    """
    Handles: Application errors, installation issues, login problems.
    Knowledge base: Technical Manual document.
    """
    messages = _build_agent_prompt(
        department="Technical",
        role_description="""You diagnose and resolve technical issues.
You can guide customers through troubleshooting steps, explain error codes,
and escalate truly complex issues when needed.
Always ask clarifying questions if you need more info (OS, browser, error message).""",
        context=state.get("context", []),
        query=state["query"],
        history=state.get("conversation_history", [])
    )
    
    response = llm.invoke(messages)
    print(f"[Technical Agent] Generated response for: '{state['query'][:40]}...'")
    
    return {
        "agent_response": response.content,
        "requires_approval": False
    }


# -----------------------------------------------------------------------------
# Billing Agent — includes human-in-the-loop detection
# -----------------------------------------------------------------------------

# Keywords that trigger human approval requirement
APPROVAL_KEYWORDS = [
    "refund", "cancel", "cancellation", "close account", "account closure",
    "compensation", "escalate", "manager", "supervisor", "chargeback"
]

def billing_agent_node(state: SupportState) -> dict:
    """
    Handles: Invoice requests, payment issues, refund requests.
    Knowledge base: Company Policy Document.
    
    KEY BEHAVIOUR: Detects high-risk requests and flags them for human approval.
    The agent still drafts a response, but it won't be sent until a human approves it.
    """
    query_lower = state["query"].lower()
    
    # Check if any approval-required keyword appears in the query
    needs_approval = any(keyword in query_lower for keyword in APPROVAL_KEYWORDS)
    
    # Adjust the prompt based on whether approval is needed
    approval_note = ""
    if needs_approval:
        approval_note = """
IMPORTANT: This appears to be a sensitive request (refund/cancellation/closure).
Draft a sympathetic acknowledgment message. Do NOT promise any specific outcome.
Tell the customer their request has been received and is under review."""
    
    messages = _build_agent_prompt(
        department="Billing",
        role_description=f"""You handle invoice queries, payment issues, and billing disputes.
You can explain charges, send invoice copies, and process standard billing adjustments.
{approval_note}""",
        context=state.get("context", []),
        query=state["query"],
        history=state.get("conversation_history", [])
    )
    
    response = llm.invoke(messages)
    
    approval_status = "pending" if needs_approval else None
    
    print(f"[Billing Agent] needs_approval={needs_approval}, approval_status={approval_status}")
    
    return {
        "agent_response": response.content,
        "requires_approval": needs_approval,
        "approval_status": approval_status
    }


# -----------------------------------------------------------------------------
# Account Agent
# -----------------------------------------------------------------------------

def account_agent_node(state: SupportState) -> dict:
    """
    Handles: Password reset, profile updates, account activation/deactivation.
    Knowledge base: FAQ Document.
    """
    messages = _build_agent_prompt(
        department="Account",
        role_description="""You help with account management tasks.
You can guide customers through password resets, profile updates,
and account activation or deactivation requests.
Always verify the customer's identity before making account changes.""",
        context=state.get("context", []),
        query=state["query"],
        history=state.get("conversation_history", [])
    )
    
    response = llm.invoke(messages)
    print(f"[Account Agent] Generated response for: '{state['query'][:40]}...'")
    
    return {
        "agent_response": response.content,
        "requires_approval": False
    }


# -----------------------------------------------------------------------------
# Memory Recall Agent — no routing needed, uses stored history
# -----------------------------------------------------------------------------

def memory_recall_agent_node(state: SupportState) -> dict:
    """
    Handles: "What was my previous issue?" type queries.
    Does NOT route to any department — answers from SQLite memory directly.
    
    This is the simplest agent: it just reads conversation_history from state
    (which was loaded from SQLite at the start) and summarizes it.
    """
    history = state.get("conversation_history", [])
    
    if not history:
        response_text = (
            "I don't have any record of previous conversations with you. "
            "This might be your first time contacting us, or our records "
            "may not have your previous interactions linked to this session. "
            "Could you describe what your issue was? I'm happy to help!"
        )
    else:
        # Format history for the LLM to summarize
        history_text = "\n".join([
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in history
        ])
        
        messages = [
            SystemMessage(content="""You are a helpful customer support agent at ABC Technologies.
The customer is asking about their previous support interactions.
Summarize their past issues clearly and helpfully."""),
            HumanMessage(content=f"""Customer's question: {state['query']}

Their conversation history:
{history_text}

Summarize what their previous issue(s) were and how they were resolved.""")
        ]
        
        response = llm.invoke(messages)
        response_text = response.content
    
    print(f"[Memory Recall Agent] Retrieved {len(history)} history entries")
    
    return {
        "agent_response": response_text,
        "requires_approval": False
    }
