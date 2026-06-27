import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph import build_graph

DIVIDER = "=" * 65


def print_header(num, query, expected):
    print(f"\n{DIVIDER}")
    print(f"  QUERY {num}: {query}")
    print(f"  Expected path: {expected}")
    print(DIVIDER)


def print_result(state):
    print(f"\n  [Intent Detected]  : {state.get('intent', 'N/A')}")
    print(f"  [Approval Required]: {state.get('requires_approval', False)}")
    print(f"  [Approval Status]  : {state.get('approval_status', 'N/A')}")
    print(f"\n  FINAL RESPONSE TO CUSTOMER:")
    print(f"  {'-'*50}")
    response = state.get("final_response", "No response generated")
    for line in response.split("\n"):
        print(f"  {line}")
    print()


# ─── Build graph once ────────────────────────────────────────────────────────
print("\n[System] Initializing Customer Support AI System...")
app = build_graph(use_hitl=True)
print("[System] Ready!\n")


# ─── Query 1: Sales ───────────────────────────────────────────────────────────
print_header(1, "What are the pricing plans available for your software?", "Sales Agent")

state_q1 = {
    "customer_id": "CUST-001",
    "customer_name": "Priya",
    "query": "What are the pricing plans available for your software?",
    "context": [],
    "conversation_history": [],
    "requires_approval": False,
    "approval_status": None,
}
config_q1 = {"configurable": {"thread_id": "thread-q1"}}
result_q1 = app.invoke(state_q1, config=config_q1)
print_result(result_q1)


# ─── Query 2: Account ────────────────────────────────────────────────────────
print_header(2, "I forgot my account password.", "Account Agent")

state_q2 = {
    "customer_id": "CUST-002",
    "customer_name": "Rahul",
    "query": "I forgot my account password.",
    "context": [],
    "conversation_history": [],
    "requires_approval": False,
    "approval_status": None,
}
config_q2 = {"configurable": {"thread_id": "thread-q2"}}
result_q2 = app.invoke(state_q2, config=config_q2)
print_result(result_q2)


# ─── Query 3: Technical ──────────────────────────────────────────────────────
print_header(3, "My application crashes whenever I upload a file.", "Technical Agent")

state_q3 = {
    "customer_id": "CUST-003",
    "customer_name": "Ananya",
    "query": "My application crashes whenever I upload a file.",
    "context": [],
    "conversation_history": [],
    "requires_approval": False,
    "approval_status": None,
}
config_q3 = {"configurable": {"thread_id": "thread-q3"}}
result_q3 = app.invoke(state_q3, config=config_q3)
print_result(result_q3)


# ─── Query 4: Billing + HITL ─────────────────────────────────────────────────
print_header(4, "I need a refund for my annual subscription.", "Billing → Human Approval")

state_q4 = {
    "customer_id": "CUST-004",
    "customer_name": "David",
    "query": "I need a refund for my annual subscription.",
    "context": [],
    "conversation_history": [],
    "requires_approval": False,
    "approval_status": None,
}
config_q4 = {"configurable": {"thread_id": "thread-q4"}}

# ── Step 1: Run until interrupt ───────────────────────────────────────────────
# LangGraph pauses BEFORE human_approval_node and returns the partial state.
print("\n  [Step 1] Running graph until HITL checkpoint...")
result_partial = app.invoke(state_q4, config=config_q4)

print(f"\n  [PAUSED] Graph interrupted for human review.")
print(f"  [Billing Agent Draft Response]:")
draft = result_partial.get("agent_response", "No draft yet")
for line in draft.split("\n"):
    print(f"    {line}")

# ── Human supervisor decision ─────────────────────────────────────────────────
print(f"\n  {'─'*50}")
print(f"  HUMAN SUPERVISOR REVIEW")
print(f"  Customer: {state_q4['customer_name']} | Query: {state_q4['query']}")
decision = input("\n  Supervisor decision (approve/reject) [default: approve]: ").strip().lower()
if decision not in ("approve", "reject"):
    decision = "approve"
approval_status = "approved" if decision == "approve" else "rejected"
print(f"  → Decision: {approval_status.upper()}")

# ── Step 2: Inject decision + resume ─────────────────────────────────────────
# update_state patches the saved checkpoint with the supervisor's decision.
# invoke(None, config) resumes from that checkpoint.
app.update_state(
    config_q4,
    {"approval_status": approval_status},
    as_node="human_approval_node",   # treat this update as coming from that node
)

print(f"\n  [Step 2] Resuming graph after human decision...")
result_q4 = app.invoke(None, config=config_q4)  # None = resume from checkpoint
print_result(result_q4)


# ─── Query 5: Memory Recall ──────────────────────────────────────────────────
# Uses CUST-001 (same as Query 1) so memory recall finds something
print_header(5, "What was my previous support issue?", "Memory Recall")

state_q5 = {
    "customer_id": "CUST-001",   # Same customer as Query 1
    "customer_name": "Priya",
    "query": "What was my previous support issue?",
    "context": [],
    "conversation_history": [],
    "requires_approval": False,
    "approval_status": None,
}
config_q5 = {"configurable": {"thread_id": "thread-q5"}}
result_q5 = app.invoke(state_q5, config=config_q5)

history = result_q5.get("conversation_history", [])
print(f"\n  [Memory entries loaded for CUST-001: {len(history)} messages]")
for i, msg in enumerate(history, 1):
    preview = msg["content"][:60] + "..." if len(msg["content"]) > 60 else msg["content"]
    print(f"    {i}. [{msg['role'].upper()}] {preview}")

print_result(result_q5)


# ─── Summary ─────────────────────────────────────────────────────────────────
print(f"\n{DIVIDER}")
print("  DEMONSTRATION COMPLETE — LangGraph 1.2.x")
print(f"{DIVIDER}")
print("  ✓ Query 1 — Sales Agent (pricing plans)")
print("  ✓ Query 2 — Account Agent (password reset)")
print("  ✓ Query 3 — Technical Agent (app crash)")
print("  ✓ Query 4 — Billing + Human Approval (refund)")
print("  ✓ Query 5 — Memory Recall (previous issue)")
print(f"\n  Customer history saved to: memory.db")
print(DIVIDER)
