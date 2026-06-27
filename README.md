# ABC Technologies — AI Customer Support System
## Built with LangGraph | Assignment Submission

---

## Project Overview

An AI-powered Customer Support Automation System using **LangGraph** that:
- Classifies customer queries into 4 departments
- Routes them to specialized AI agents
- Retrieves relevant info from company documents (RAG)
- Remembers past customer interactions (SQLite)
- Escalates sensitive requests to human supervisors (HITL)
- Validates all responses through a supervisor agent

---

## Project Structure

```
customer_support/
├── state.py                    # Task 2: State schema (TypedDict)
├── graph.py                    # Main graph assembly (all edges + nodes wired)
├── demo.py                     # Task 10: Demonstration with 5 queries
├── memory.db                   # SQLite: customer interaction history
├── checkpoints.db              # SQLite: LangGraph state checkpoints
├── nodes/
│   ├── intent_classifier.py    # Task 3: Intent classification node
│   ├── agents.py               # Tasks 4+5: Router + 5 department agents
│   ├── rag.py                  # Task 6: RAG pipeline (FAISS + OpenAI embeddings)
│   └── memory_hitl_supervisor.py  # Tasks 7+8+9: Memory, HITL, Supervisor
└── README.md
```

---

## Setup Instructions

### 1. Install dependencies
```bash
pip install langgraph langchain-openai langchain-community faiss-cpu
```

### 2. Set your OpenAI API key
```bash
export OPENAI_API_KEY="sk-your-key-here"
```

### 3. Run the demo
```bash
cd customer_support
python demo.py
```

---

## Architecture Summary

```
Customer Query
     ↓
Memory Load (SQLite)
     ↓
RAG Retrieval (FAISS)
     ↓
Intent Classification (LLM)
     ↓
Conditional Router
  ├── Sales Agent      → Supervisor → Memory Save → END
  ├── Technical Agent  → Supervisor → Memory Save → END
  ├── Billing Agent    → [HITL Check]
  │       ├── High risk → Human Approval → Supervisor → Memory Save → END
  │       └── Normal    → Supervisor → Memory Save → END
  ├── Account Agent    → Supervisor → Memory Save → END
  └── Memory Recall    → Supervisor → Memory Save → END
```

---

## Key Concepts

| Concept | Implementation |
|---|---|
| **State** | `TypedDict` with `Annotated[List, operator.add]` for context + history |
| **Intent Classification** | GPT-4o-mini with temperature=0 for deterministic routing |
| **RAG** | FAISS vector store + OpenAI embeddings + RecursiveCharacterTextSplitter |
| **Memory** | SQLite via raw SQL + LangGraph's `SqliteSaver` checkpointer |
| **HITL** | `interrupt_before=["human_approval_node"]` + `app.update_state()` |
| **Supervisor** | Final LLM pass to validate quality before customer delivery |

---

## Sample Queries and Expected Paths

| # | Query | Path |
|---|---|---|
| 1 | "What are the pricing plans?" | Sales Agent |
| 2 | "I forgot my password" | Account Agent |
| 3 | "My app crashes on file upload" | Technical Agent |
| 4 | "I need a refund for my annual plan" | Billing → **Human Approval** |
| 5 | "What was my previous issue?" | Memory Recall |

---

## Author
VIT-AP University | B.Tech CSE | IBM Agentic AI Professional Program
