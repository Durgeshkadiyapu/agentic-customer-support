"""
Main Graph Assembly — Updated for LangGraph 1.2.x
===================================================

KEY CHANGES vs older LangGraph versions:
-----------------------------------------
1. Import START from langgraph.graph (required in 1.x — replaces set_entry_point)
2. MemorySaver replaces SqliteSaver for the checkpointer (SqliteSaver now lives in
   the separate 'langgraph-checkpoint-sqlite' package; MemorySaver is built-in)
3. graph.set_entry_point("node") is deprecated — use add_edge(START, "node") instead
4. The rest of the API (add_node, add_edge, add_conditional_edges,
   interrupt_before, update_state, invoke) is unchanged in 1.2.x

NOTE ON SqliteSaver:
  If you want persistent checkpoints across restarts, install the extra package:
    pip install langgraph-checkpoint-sqlite
  Then swap:
    from langgraph.checkpoint.sqlite import SqliteSaver
    checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
  For this assignment, MemorySaver works fine within one Python session.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.graph import StateGraph, START, END          # <-- START added
from langgraph.checkpoint.memory import MemorySaver         # <-- built-in, no extra install

from state import SupportState
from nodes.intent_classifier import intent_classification_node
from agents.agents import (
    route_by_intent,
    sales_agent_node,
    technical_agent_node,
    billing_agent_node,
    account_agent_node,
    memory_recall_agent_node,
)
from nodes.rag import rag_retrieval_node
from nodes.memory_hitl_supervisor import (
    memory_load_node,
    memory_save_node,
    human_approval_node,
    should_require_approval,
    supervisor_node,
)


def build_graph(use_hitl: bool = True):
    """
    Builds and compiles the LangGraph workflow.

    Graph flow:
        START
          → memory_load_node
          → rag_retrieval_node
          → intent_classification_node
          → [conditional] sales / technical / billing / account / memory_recall
          → (billing may go through human_approval_node first)
          → supervisor_node
          → memory_save_node
          → END
    """

    graph = StateGraph(SupportState)

    # ── Nodes ─────────────────────────────────────────────────────────────
    graph.add_node("memory_load_node",           memory_load_node)
    graph.add_node("rag_retrieval_node",          rag_retrieval_node)
    graph.add_node("intent_classification_node",  intent_classification_node)

    graph.add_node("sales_agent",                sales_agent_node)
    graph.add_node("technical_agent",            technical_agent_node)
    graph.add_node("billing_agent",              billing_agent_node)
    graph.add_node("account_agent",              account_agent_node)
    graph.add_node("memory_recall_agent",        memory_recall_agent_node)

    graph.add_node("human_approval_node",        human_approval_node)
    graph.add_node("supervisor_node",            supervisor_node)
    graph.add_node("memory_save_node",           memory_save_node)

    # ── Edges ──────────────────────────────────────────────────────────────
    # CHANGE: use add_edge(START, ...) instead of set_entry_point()
    graph.add_edge(START, "memory_load_node")
    graph.add_edge("memory_load_node",          "rag_retrieval_node")
    graph.add_edge("rag_retrieval_node",         "intent_classification_node")

    # Conditional routing after classification
    graph.add_conditional_edges(
        "intent_classification_node",
        route_by_intent,
        {
            "sales_agent":          "sales_agent",
            "technical_agent":      "technical_agent",
            "billing_agent":        "billing_agent",
            "account_agent":        "account_agent",
            "memory_recall_agent":  "memory_recall_agent",
        },
    )

    # Non-billing agents go straight to supervisor
    graph.add_edge("sales_agent",               "supervisor_node")
    graph.add_edge("technical_agent",           "supervisor_node")
    graph.add_edge("account_agent",             "supervisor_node")
    graph.add_edge("memory_recall_agent",       "supervisor_node")

    # Billing may need human approval
    graph.add_conditional_edges(
        "billing_agent",
        should_require_approval,
        {
            "human_approval_node":  "human_approval_node",
            "supervisor_node":      "supervisor_node",
        },
    )

    graph.add_edge("human_approval_node",       "supervisor_node")
    graph.add_edge("supervisor_node",           "memory_save_node")
    graph.add_edge("memory_save_node",          END)

    # ── Compile ────────────────────────────────────────────────────────────
    checkpointer = MemorySaver()        # built-in, works with interrupt_before

    if use_hitl:
        app = graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["human_approval_node"],
        )
    else:
        app = graph.compile(checkpointer=checkpointer)

    print("[Graph] LangGraph 1.2.x graph compiled successfully")
    return app
