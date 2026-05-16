"""
Instrumented LangGraph agent.

This mirrors src/agent/nodes.py but emits OpenTelemetry spans for rewrite,
retrieve, grade, generate, and policy signals.
"""
import json
import os
import re
import sys
import time

from langchain_core.output_parsers import StrOutputParser


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from agent.edges import decide_after_grade  # noqa: E402
from agent.prompts import GENERATE_PROMPT, SCIFACT_GENERATE_PROMPT, GRADE_BATCH_PROMPT, GRADE_PROMPT, REWRITE_PROMPT  # noqa: E402
from agent.state import AgentState  # noqa: E402
from readiness.policy import check_policies  # noqa: E402
from readiness.telemetry import span  # noqa: E402


COST_INPUT_PER_M = float(os.getenv("AZURE_COST_INPUT_PER_M", "1.25"))
COST_OUTPUT_PER_M = float(os.getenv("AZURE_COST_OUTPUT_PER_M", "10.00"))

MAX_DOC_CHARS_IN_GRADE = 600


def _parse_grade_json(raw: str, n_docs: int) -> list:
    """Parse LLM batch grade response, handling markdown fences and extra text."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Find all [...] blocks, take the last one (usually the actual answer array)
    matches = re.findall(r"\[[^\[\]]*\]", text, re.DOTALL)
    for candidate in reversed(matches):
        try:
            verdicts = json.loads(candidate)
            if isinstance(verdicts, list) and len(verdicts) == n_docs:
                return [str(v).strip().lower() for v in verdicts]
        except (json.JSONDecodeError, ValueError):
            continue
    return ["yes"] * n_docs


def make_instrumented_nodes(retriever, llm):
    def rewrite_query(state: AgentState) -> dict:
        with span("rag.rewrite", exit_mode=state.get("exit_mode", "L12")) as span_obj:
            chain = REWRITE_PROMPT | llm | StrOutputParser()
            rewritten = chain.invoke({"question": state["original_question"]}).strip()
            rewrite_count = state.get("rewrite_count", 0) + 1
            span_obj.set_attribute("rewrite_count", rewrite_count)
            span_obj.set_attribute("output_len", len(rewritten))
            return {
                "rewritten_question": rewritten,
                "rewrite_count": rewrite_count,
            }

    def retrieve(state: AgentState) -> dict:
        exit_mode = state.get("exit_mode", "L12")
        retriever.switch_to(exit_mode)
        query = state.get("rewritten_question") or state["original_question"]

        t0 = time.perf_counter()
        with span("rag.retrieve", exit_mode=exit_mode, top_k=retriever.top_k) as span_obj:
            # Sub-span: encode
            t_enc0 = time.perf_counter()
            with span("rag.retrieve.encode", exit_mode=exit_mode) as enc_span:
                q_vec = retriever.encoder.encode([query], exit_mode=exit_mode)
                encode_ms = (time.perf_counter() - t_enc0) * 1000
                enc_span.set_attribute("encode_ms", round(encode_ms, 1))

            # Sub-span: search
            t_srch0 = time.perf_counter()
            _FIELD_MAP = {
                "L12": "vec_l12", "L10": "vec_l10",
                "L10_RAW": "vec_l10_raw", "L12_INT8": "vec_l12_int8",
            }
            anns_field = _FIELD_MAP.get(exit_mode, "vec_l12")
            with span("rag.retrieve.search", exit_mode=exit_mode) as srch_span:
                results = retriever.client.search(
                    collection_name=retriever.collection,
                    data=q_vec.tolist(),
                    anns_field=anns_field,
                    limit=retriever.top_k,
                    output_fields=["doc_id", "title", "content"],
                )
                search_ms = (time.perf_counter() - t_srch0) * 1000
                srch_span.set_attribute("search_ms", round(search_ms, 1))

            # Build Document list from results
            from langchain_core.documents import Document
            docs = []
            for hit in results[0]:
                entity = hit["entity"]
                docs.append(
                    Document(
                        page_content=entity["content"],
                        metadata={
                            "doc_id": entity["doc_id"],
                            "title": entity["title"],
                            "retrieval_score": round(hit["distance"], 4),
                            "exit_mode": exit_mode,
                        },
                    )
                )

            retrieval_ms = (time.perf_counter() - t0) * 1000
            span_obj.set_attribute("n_retrieved", len(docs))
            span_obj.set_attribute("retrieval_ms", retrieval_ms)
            span_obj.set_attribute("encode_ms", round(encode_ms, 1))
            span_obj.set_attribute("search_ms", round(search_ms, 1))
            if docs:
                scores = [float(doc.metadata.get("retrieval_score", 0)) for doc in docs]
                span_obj.set_attribute("top_score", scores[0])
                span_obj.set_attribute("mean_score", sum(scores) / len(scores))
            return {"retrieved_docs": docs, "retrieval_ms": round(retrieval_ms, 1)}

    def grade_documents(state: AgentState) -> dict:
        with span("rag.grade") as span_obj:
            docs = state["retrieved_docs"]
            question = state.get("rewritten_question") or state["original_question"]

            if not docs:
                span_obj.set_attribute("n_input", 0)
                span_obj.set_attribute("n_relevant", 0)
                span_obj.set_attribute("hit_at_k", 0)
                span_obj.set_attribute("grade_calls", 0)
                return {"relevant_docs": []}

            numbered_docs = "\n\n".join(
                f"[{i+1}] {doc.page_content[:MAX_DOC_CHARS_IN_GRADE]}"
                for i, doc in enumerate(docs)
            )

            chain = GRADE_BATCH_PROMPT | llm | StrOutputParser()
            raw = chain.invoke({"question": question, "numbered_docs": numbered_docs})
            verdicts = _parse_grade_json(raw, len(docs))

            # Track parse success for paper diagnostics
            fallback = verdicts == ["yes"] * len(docs)
            span_obj.set_attribute("grade_parse_ok", not fallback)

            relevant = [doc for doc, verdict in zip(docs, verdicts) if verdict == "yes"]

            span_obj.set_attribute("n_input", len(docs))
            span_obj.set_attribute("n_relevant", len(relevant))
            span_obj.set_attribute("hit_at_k", 1 if relevant else 0)
            span_obj.set_attribute("grade_calls", 1)
            return {"relevant_docs": relevant}

    def generate(state: AgentState) -> dict:
        with span("rag.generate", exit_mode=state.get("exit_mode", "L12")) as span_obj:
            docs = state.get("relevant_docs") or state["retrieved_docs"]
            context = "\n\n---\n\n".join(doc.page_content for doc in docs)

            task_type = state.get("task_type", "single_hop")
            prompt = SCIFACT_GENERATE_PROMPT if task_type == "fact_checking" else GENERATE_PROMPT
            chain = prompt | llm | StrOutputParser()
            answer = chain.invoke(
                {
                    "context": context,
                    "question": state["original_question"],
                }
            )

            input_tokens = (len(context) + len(state["original_question"])) // 4
            output_tokens = len(answer) // 4
            cost_usd = (
                input_tokens * COST_INPUT_PER_M / 1e6
                + output_tokens * COST_OUTPUT_PER_M / 1e6
            )

            contexts_list = [doc.page_content for doc in docs]
            policy = check_policies(answer, contexts_list, state["original_question"])

            span_obj.set_attribute("answer_len", len(answer))
            span_obj.set_attribute("context_len", len(context))
            span_obj.set_attribute("input_tokens", input_tokens)
            span_obj.set_attribute("output_tokens", output_tokens)
            span_obj.set_attribute("cost_usd", round(cost_usd, 6))
            span_obj.set_attribute("policy_passed", policy.passed)
            span_obj.set_attribute("policy_n_violations", policy.n_violations)
            span_obj.set_attribute("policy_compliance_rate", policy.compliance_rate)
            for violation in policy.violations:
                span_obj.set_attribute(f"policy.{violation}", True)

            return {"generation": answer}

    return rewrite_query, retrieve, grade_documents, generate


def build_instrumented_agent(retriever, llm):
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, StateGraph

    rewrite, retrieve, grade, generate = make_instrumented_nodes(retriever, llm)

    wf = StateGraph(AgentState)
    wf.add_node("rewrite", rewrite)
    wf.add_node("retrieve", retrieve)
    wf.add_node("grade", grade)
    wf.add_node("generate", generate)
    wf.set_entry_point("rewrite")
    wf.add_edge("rewrite", "retrieve")
    wf.add_edge("retrieve", "grade")
    wf.add_edge("generate", END)
    wf.add_conditional_edges(
        "grade",
        decide_after_grade,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    return wf.compile(checkpointer=MemorySaver())
