"""
Defines the LangGraph workflow:
START → pii_guardrail → pinecone → (if use_web_search is True) → web_search → generate → END
Every node appends a {"heading": ..., "text": ...} entry to workflow_trace for the frontend sidebar.
"""
import re
from typing import TypedDict, List, Dict, Any, Annotated, Optional
import litellm
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langchain_core.messages import HumanMessage, AIMessage
from litellm.caching.caching import Cache

from guardrails import mask_pii
from config import LLM_MODELS, LLM_TIMEOUT, LLM_MAX_RETRIES, RAG_TOP_K, TAVILY_API_KEY
from vector_db import search_chroma
from web_search import search_tavily

# Drop unsupported params automatically (e.g., temperature on certain Gemini models)
litellm.drop_params = True

# Enable in-memory exact-match caching
litellm.cache = Cache(type="local")

# 1. Graph State
class RAGState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    use_web_search: bool
    tavily_max_results: int
    requires_hr_approval: bool
    pinecone_docs: List[Dict[str, Any]]
    tavily_docs: List[Dict[str, Any]]
    answer: str
    citations: List[Dict[str, Any]]
    workflow_trace: List[Dict[str, str]]


_LEAVE_EXCEPTION_RE = re.compile(
    r"\b(?:leave|pto|vacation|sick\s+leave|annual\s+leave|carry\s*forward|encashment|maternity|paternity|bereavement|unpaid\s+leave|sabbatical)\b"
    r".*\b(?:exception|extra|additional|extend|override|special\s+approval|approve|request\s+approval|more\s+than|beyond|exceed|waive)\b"
    r"|\b(?:exception|extra|additional|extend|override|special\s+approval)\b"
    r".*\b(?:leave|pto|vacation|sick\s+leave|annual\s+leave|carry\s*forward)\b",
    re.IGNORECASE,
)


def is_leave_exception_request(query: str) -> bool:
    """Detect whether a query is requesting a leave-policy exception requiring HR approval."""
    return bool(_LEAVE_EXCEPTION_RE.search(query or ""))


# 2. Nodes
def pii_node(state: RAGState) -> Dict[str, Any]:
    clean_query, found = mask_pii(state["query"])
    if found:
        detail = f"pii_detected: true ({', '.join(found)} redacted)"
    else:
        detail = "pii_detected: false"

    return {
        "query": clean_query,
        "workflow_trace": state.get("workflow_trace", []) + [
            {
                "heading": "Intent & Query Guardrail",
                "text": detail,
            }
        ],
    }


def pinecone_node(state: RAGState) -> Dict[str, Any]:
    docs, trace = search_chroma(state["query"], top_k=RAG_TOP_K)
    return {
        "pinecone_docs": docs,
        "workflow_trace": state.get("workflow_trace", []) + [trace],
    }


def route_after_pinecone(state: RAGState) -> str:
    if state.get("use_web_search", False) and bool(TAVILY_API_KEY):
        return "web_search"
    return "generate"


def tavily_node(state: RAGState) -> Dict[str, Any]:
    max_res = state.get("tavily_max_results", 3)
    docs, trace = search_tavily(state["query"], max_results=max_res)
    return {
        "tavily_docs": docs,
        "workflow_trace": state.get("workflow_trace", []) + [trace],
    }


def generate_node(state: RAGState) -> Dict[str, Any]:
    p_docs = state.get("pinecone_docs", [])
    t_docs = state.get("tavily_docs", [])
    all_docs = p_docs + t_docs

    context_blocks = []
    citations = []

    for i, doc in enumerate(all_docs, start=1):
        label = f"[{i}]"
        if doc["source_type"] == "pinecone":
            source_info = f"Internal KB (authoritative) | {doc['title']} (page {doc['page']}) | {doc['score_pct']}%"
        else:
            source_info = f"Web (supplementary) | {doc['title']} ({doc['url']}) | {doc['score_pct']}%"

        context_blocks.append(f"{label} ({source_info})\n{doc['content']}")
        citations.append({
            "id": i,
            "type": doc["source_type"],
            "title": doc["title"],
            "score_pct": doc["score_pct"],
            "ref": f"page {doc['page']}" if doc["source_type"] == "pinecone" else doc["url"],
        })

    context_text = "\n\n".join(context_blocks) if context_blocks else "No context found."

    prompt = f"""Answer the user's question using ONLY the context below.
                Cite your sources inline using [1], [2], etc.

                Source precedence & grounding rules:
                - Internal KB sources are authoritative for company policies and internal procedures.
                - Web sources are supplementary; use them for external or time-sensitive information.
                - If a web source contradicts an internal KB source, prioritize the internal KB source, briefly note the conflict, and cite both.
                - If the question asks for the latest/current external updates, prefer the web source and say so.
                - If the provided context does not contain sufficient evidence to answer the question, state clearly that the internal documents do not contain enough information instead of inventing an answer.

                Context:
                {context_text}

                Question: {state['query']}
                """

    trace = list(state.get("workflow_trace", []))
    if not state.get("use_web_search", False):
        trace.append({
            "heading": "Tavily Web Search",
            "text": "Skipped (web search toggle is OFF)",
        })
    elif not TAVILY_API_KEY:
        trace.append({
            "heading": "Tavily Web Search",
            "text": "Disabled (TAVILY_API_KEY not configured)",
        })

    try:
        response = litellm.completion(
            model=LLM_MODELS[0],
            fallbacks=LLM_MODELS[1:],
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=LLM_TIMEOUT,
            num_retries=LLM_MAX_RETRIES,
            cache={"ttl": 3600},  # Optional: cache identical prompts for 1 hour
        )
        answer_text = response.choices[0].message.content
        used_model = response.model
        cache_hit = bool(response._hidden_params.get("cache_hit"))
        llm_trace_text = (
            f"{used_model} (cache hit) using {len(all_docs)} sources"
            if cache_hit
            else f"{used_model} grounded response using {len(all_docs)} sources"
        )
    except litellm.RateLimitError:
        answer_text = "The LLM provider rate limit was reached. Please wait a moment and try again."
        llm_trace_text = f"{LLM_MODELS[0]} rate-limited"
    except litellm.Timeout:
        answer_text = "The LLM request timed out. Please try again."
        llm_trace_text = f"{LLM_MODELS[0]} timed out after {LLM_TIMEOUT}s"
    except Exception as exc:
        answer_text = f"Unable to generate a response right now ({type(exc).__name__})."
        llm_trace_text = f"{LLM_MODELS[0]} failed ({type(exc).__name__})"

    # Scrub any PII that might have been leaked from retrieved documents or web results
    answer_text, output_pii_found = mask_pii(answer_text)
    if output_pii_found:
        trace.append({
            "heading": "Output PII Guardrail",
            "text": f"Redacted output PII ({', '.join(output_pii_found)})",
        })

    trace.append({
        "heading": "LLM Synthesis",
        "text": llm_trace_text,
    })
    trace.append({
        "heading": "Citation Verification",
        "text": f"Mapped {len(p_docs)}-[KB] and {len(t_docs)}-[WEB] scores",
    })

    return {
        "answer": answer_text,
        "citations": citations,
        "workflow_trace": trace,
        "messages": [
            HumanMessage(content=state["query"]),
            AIMessage(content=answer_text),
        ],
    }


def route_after_generate(state: RAGState) -> str:
    """Route to HR approval interrupt if this query requests a leave-policy exception."""
    if state.get("requires_hr_approval"):
        return "hr_approval"
    return END


def hr_approval_node(state: RAGState) -> dict:
    """Pause the LangGraph workflow via interrupt() until HR approves or rejects."""
    trace = list(state.get("workflow_trace", []))
    decision_payload = interrupt(
        {
            "type": "hr_leave_exception",
            "question": state.get("query", ""),
            "policy_summary": state.get("answer", ""),
        }
    )

    decision = str((decision_payload or {}).get("decision", "rejected")).lower()
    hr_note = str((decision_payload or {}).get("hr_note", "")).strip()
    if decision == "approved":
        final_text = "✅ **HR Decision: Approved**\n\nYour leave-policy exception request has been approved by HR."
    else:
        final_text = "❌ **HR Decision: Rejected**\n\nYour leave-policy exception request has been rejected by HR."
    if hr_note:
        final_text += f"\n\n**HR Note:** {hr_note}"

    trace.append(
        {
            "heading": "HR Approval (HITL)",
            "text": f"HR {decision} the leave-policy exception request.",
        }
    )
    return {
        "answer": final_text,
        "workflow_trace": trace,
        "messages": [AIMessage(content=final_text)],
    }


# 3. Build & Compile Graph
builder = StateGraph(RAGState)
builder.add_node("pii_guardrail", pii_node)
builder.add_node("pinecone", pinecone_node)
builder.add_node("web_search", tavily_node)
builder.add_node("generate", generate_node)
builder.add_node("hr_approval", hr_approval_node)

builder.add_edge(START, "pii_guardrail")
builder.add_edge("pii_guardrail", "pinecone")
builder.add_conditional_edges("pinecone",route_after_pinecone,{"web_search": "web_search", "generate": "generate"},)
builder.add_edge("web_search", "generate")
builder.add_conditional_edges("generate", route_after_generate, {"hr_approval": "hr_approval", END: END})
builder.add_edge("hr_approval", END)

def compile_rag_graph(checkpointer: Optional[Any] = None):
    """Compile the RAG workflow graph with the provided persistent checkpointer."""
    return builder.compile(checkpointer=checkpointer)


# Stateless default for CLI scripts; FastAPI compiles with AsyncPostgresSaver in lifespan
rag_graph = compile_rag_graph()


# Save visual graph diagram
# png_bytes = rag_graph.get_graph().draw_mermaid_png()
# with open("graph.png", "wb") as f:
#     f.write(png_bytes)

# print("Saved graph to graph.png")


# ------------------------------------------    Testing Current File   -------------------------------------------
if __name__ == "__main__":

    def run_test(label: str, query: str, use_web_search: bool, max_results: int = 2, thread_id: str = "test-1"):
        print(f"\n================ {label} ================")
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "query": query,
            "use_web_search": use_web_search,
            "tavily_max_results": max_results,
            "pinecone_docs": [],
            "tavily_docs": [],
            "answer": "",
            "citations": [],
            "workflow_trace": [],
        }
        result = rag_graph.invoke(initial_state, config=config)

        print("\n[Workflow Trace]")
        for step in result["workflow_trace"]:
            print(f"  • {step['heading']}: {step['text']}")

        print("\n[Answer]")
        print(result["answer"])

        print("\n[Citations]")
        for c in result["citations"]:
            tag = "PINECONE" if c["type"] == "pinecone" else "TAVILY"
            print(f"  [{c['id']}] ({tag} | {c['score_pct']}%) {c['title']} — {c['ref']}")

    # Test 1: Pinecone only (Tavily OFF)
    run_test(
        label="TEST 1: WEB SEARCH OFF",
        query="What is in the uploaded documents?",
        use_web_search=False,
        thread_id="session-1",
    )

    # Test 2: Pinecone + Tavily (Tavily ON)
    run_test(
        label="TEST 2: WEB SEARCH ON",
        query="What are the latest LangGraph updates in 2026?",
        use_web_search=True,
        max_results=2,
        thread_id="session-2",
    )