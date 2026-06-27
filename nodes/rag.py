from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
# -------------------------------------------------------------------------
# STEP 1: Define Company Knowledge Base Documents
# -------------------------------------------------------------------------
# In a real system, these would be loaded from actual files (PDF, DOCX, etc.)
# For this assignment, we define them as strings.
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import SupportState

COMPANY_DOCUMENTS = {
    
    "company_policy": """
ABC TECHNOLOGIES — COMPANY POLICY DOCUMENT

REFUND POLICY:
- Customers may request refunds within 30 days of purchase.
- Annual subscription refunds are prorated based on unused months.
- Monthly subscription refunds are available within 7 days of billing cycle.
- Refund requests must be submitted via the support portal or email.
- Processing time: 5–10 business days after approval.
- Refunds are not available for add-on modules used during the subscription.

CANCELLATION POLICY:
- Customers can cancel their subscription at any time.
- Cancellation takes effect at the end of the current billing period.
- Data is retained for 90 days post-cancellation before deletion.
- Customers may reactivate within 90 days without data loss.

ACCOUNT CLOSURE:
- Account closure requests require 24 hours processing time.
- All data is permanently deleted after closure (non-reversible).
- Open invoices must be cleared before account closure is approved.

COMPENSATION POLICY:
- Service downtime exceeding 4 hours: 10% credit on next invoice.
- Service downtime exceeding 24 hours: 25% credit on next invoice.
- All compensation requests are reviewed by the billing team.
""",

    "pricing_guide": """
ABC TECHNOLOGIES — PRICING GUIDE

SUBSCRIPTION PLANS:

1. STARTER PLAN — ₹999/month (or ₹9,999/year — save 2 months)
   - Up to 5 users
   - 10 GB cloud storage
   - Basic reporting
   - Email support (48-hour response)
   - Suitable for: Freelancers and small teams

2. PROFESSIONAL PLAN — ₹2,999/month (or ₹29,999/year — save 2 months)
   - Up to 25 users
   - 100 GB cloud storage
   - Advanced analytics & custom reports
   - Priority email + chat support (4-hour response)
   - API access (1,000 calls/month)
   - Suitable for: Growing businesses

3. ENTERPRISE PLAN — ₹7,999/month (or ₹79,999/year — save 2 months)
   - Unlimited users
   - 1 TB cloud storage
   - Full analytics suite + AI insights
   - 24/7 dedicated support + account manager
   - Unlimited API access
   - SSO + Advanced security (SOC 2 compliant)
   - Suitable for: Large organizations

ADD-ONS:
- Extra storage: ₹499/month per 50 GB
- Additional API calls: ₹999/month per 5,000 calls
- Custom integrations: Starting at ₹4,999 (one-time)

FREE TRIAL: All plans include a 14-day free trial. No credit card required.
""",

    "technical_manual": """
ABC TECHNOLOGIES — TECHNICAL MANUAL

SYSTEM REQUIREMENTS:
- Browser: Chrome 90+, Firefox 85+, Edge 90+, Safari 14+
- Internet: Minimum 5 Mbps (10 Mbps recommended)
- OS: Windows 10+, macOS 10.15+, Ubuntu 20.04+
- RAM: 4 GB minimum, 8 GB recommended

COMMON ISSUES AND SOLUTIONS:

1. APPLICATION CRASH ON FILE UPLOAD
   Cause: File size exceeds limit or unsupported format.
   Solution:
   a) Check file size — maximum allowed is 50 MB per file.
   b) Supported formats: PDF, DOCX, XLSX, PNG, JPG, CSV.
   c) Clear browser cache: Settings → Privacy → Clear browsing data.
   d) Try uploading in Chrome (most stable browser).
   e) If issue persists, disable browser extensions and retry.
   f) Contact technical support with error screenshot if unresolved.

2. LOGIN ISSUES
   Cause: Incorrect credentials, account locked, or session expired.
   Solution:
   a) Use "Forgot Password" on the login page for reset link.
   b) Check if Caps Lock is on.
   c) Account locks after 5 failed attempts — wait 15 minutes.
   d) Clear cookies and try again.
   e) Contact support if MFA is causing issues.

3. INSTALLATION ERRORS
   Error Code E001: Insufficient permissions — run as administrator.
   Error Code E002: Outdated OS — update to minimum required version.
   Error Code E003: Antivirus blocking — add app to whitelist.

4. PERFORMANCE ISSUES
   - Slow loading: Check internet speed; try a different browser.
   - Data not syncing: Check sync status in Settings → Sync.
   - Reports taking long: Large datasets may take 2–5 minutes.
""",

    "faq_document": """
ABC TECHNOLOGIES — FREQUENTLY ASKED QUESTIONS

Q: How do I reset my password?
A: Click "Forgot Password" on the login page. Enter your registered email.
   You will receive a reset link within 2 minutes. The link expires in 30 minutes.
   If you don't receive the email, check your spam folder.

Q: How do I update my profile?
A: Log in → Click your avatar (top right) → Select "Profile Settings" → Edit fields → Save.

Q: How do I add or remove users from my account?
A: Go to Settings → Team Management → Add User / Remove User.
   Only account admins can perform this action.

Q: How do I activate my account?
A: Check your registration email for the activation link. Links expire in 48 hours.
   If expired, visit the login page and click "Resend Activation Email".

Q: How do I deactivate my account temporarily?
A: Settings → Account → Deactivate Account. You can reactivate anytime by logging in.
   Your data is retained during deactivation.

Q: How do I download my invoice?
A: Settings → Billing → Invoice History → Download PDF for any invoice.

Q: Can I switch plans mid-subscription?
A: Yes! Upgrades are immediate (prorated). Downgrades take effect at next billing cycle.

Q: Is there a mobile app?
A: Yes — available on iOS (App Store) and Android (Google Play). Search "ABC Technologies".

Q: What is your data backup policy?
A: Data is backed up every 6 hours. Backups are retained for 30 days.

Q: How do I contact support?
A: Email: support@abctech.com | Chat: Available in-app | Phone: 1800-ABC-TECH (Mon–Fri, 9AM–6PM IST)
"""
}

# -------------------------------------------------------------------------
# STEP 2: Build the FAISS Vector Store
# -------------------------------------------------------------------------

def build_vector_store() -> FAISS:
    """
    Converts all company documents into a searchable vector store.
    
    Steps:
    1. Wrap each document string in a LangChain Document object
       (which carries both content + metadata)
    2. Split documents into overlapping chunks
       (so context doesn't get cut off at chunk boundaries)
    3. Embed each chunk using OpenAI's embedding model
    4. Store in FAISS for fast similarity search
    """
    
    # Step 1: Create LangChain Document objects
    documents = []
    for doc_name, content in COMPANY_DOCUMENTS.items():
        documents.append(Document(
            page_content=content,
            metadata={"source": doc_name}  # so we know which doc a chunk came from
        ))
    
    # Step 2: Split into chunks
    # chunk_size=500: each chunk is ~500 characters
    # chunk_overlap=50: chunks overlap by 50 chars so sentences aren't cut mid-way
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    splits = text_splitter.split_documents(documents)
    
    print(f"[RAG] Split {len(documents)} documents into {len(splits)} chunks")
    
    # Step 3 & 4: Embed + store in FAISS
    embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)
    vector_store = FAISS.from_documents(splits, embeddings)
    
    print(f"[RAG] Vector store built with {vector_store.index.ntotal} vectors")
    return vector_store


# -------------------------------------------------------------------------
# STEP 3: RAG Retrieval Node (runs inside the graph)
# -------------------------------------------------------------------------

# Build once at startup, reuse across all queries
# (Expensive to rebuild; embeddings API costs money)
_vector_store = None

def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = build_vector_store()
    return _vector_store


def rag_retrieval_node(state: SupportState) -> dict:
    """
    LangGraph node that retrieves relevant document chunks for the query.
    
    How similarity search works:
    1. The query is embedded into a vector (list of ~1500 numbers)
    2. FAISS finds the stored vectors most similar to the query vector
    3. The top-k matching chunks are returned
    
    Example:
      Query: "What are your refund rules?"
      → FAISS finds chunks about "REFUND POLICY" from company_policy.txt
      → Those chunks are added to state["context"]
      → The billing_agent then uses these chunks in its prompt
    """
    
    query = state["query"]
    vector_store = get_vector_store()
    
    # Retrieve top 3 most relevant chunks
    # k=3 is a balance: enough context without overwhelming the LLM prompt
    relevant_docs = vector_store.similarity_search(query, k=3)
    
    # Extract just the text content from each document chunk
    context_chunks = [doc.page_content for doc in relevant_docs]
    
    # Log which sources were retrieved
    sources = [doc.metadata.get("source", "unknown") for doc in relevant_docs]
    print(f"[RAG] Retrieved {len(context_chunks)} chunks for query: '{query[:40]}...'")
    print(f"[RAG] Sources: {sources}")
    
    # We RETURN (not replace) context — because state["context"] uses operator.add
    # This means: existing context + new chunks = combined context
    return {"context": context_chunks}
