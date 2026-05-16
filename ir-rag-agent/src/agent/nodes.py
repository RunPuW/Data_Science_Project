import json
import re
import time

from agent.prompts import GENERATE_PROMPT, GRADE_BATCH_PROMPT, GRADE_PROMPT, REWRITE_PROMPT
from agent.state import AgentState
from langchain_core.output_parsers import StrOutputParser

MAX_DOC_CHARS_IN_GRADE = 600


def _parse_grade_json(raw: str, n_docs: int) -> list:
    """Parse LLM batch grade response, handling markdown fences and extra text."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    matches = re.findall(r"\[[^\[\]]*\]", text, re.DOTALL)
    for candidate in reversed(matches):
        try:
            verdicts = json.loads(candidate)
            if isinstance(verdicts, list) and len(verdicts) == n_docs:
                return [str(v).strip().lower() for v in verdicts]
        except (json.JSONDecodeError, ValueError):
            continue
    return ["yes"] * n_docs


def make_nodes(retriever, llm):
    def rewrite_query(state: AgentState) -> dict:
        chain = REWRITE_PROMPT | llm | StrOutputParser()
        rewritten = chain.invoke({"question": state["original_question"]})
        return {
            "rewritten_question": rewritten.strip(),
            "rewrite_count": state.get("rewrite_count", 0) + 1,
        }

    def retrieve(state: AgentState) -> dict:
        exit_mode = state.get("exit_mode", "L12")
        retriever.switch_to(exit_mode)

        query = state.get("rewritten_question") or state["original_question"]

        t0 = time.time()
        docs = retriever.invoke(query)
        ms = (time.time() - t0) * 1000

        return {"retrieved_docs": docs, "retrieval_ms": round(ms, 1)}

    def grade_documents(state: AgentState) -> dict:
        docs = state["retrieved_docs"]
        question = state.get("rewritten_question") or state["original_question"]

        if not docs:
            return {"relevant_docs": []}

        numbered_docs = "\n\n".join(
            f"[{i+1}] {doc.page_content[:MAX_DOC_CHARS_IN_GRADE]}"
            for i, doc in enumerate(docs)
        )

        chain = GRADE_BATCH_PROMPT | llm | StrOutputParser()
        raw = chain.invoke({"question": question, "numbered_docs": numbered_docs})
        verdicts = _parse_grade_json(raw, len(docs))

        relevant = [doc for doc, verdict in zip(docs, verdicts) if verdict == "yes"]
        return {"relevant_docs": relevant}

    def generate(state: AgentState) -> dict:
        docs = state.get("relevant_docs") or state["retrieved_docs"]
        context = "\n\n---\n\n".join(
            f"[{doc.metadata.get('title', '')}]\n{doc.page_content}" for doc in docs
        )
        chain = GENERATE_PROMPT | llm | StrOutputParser()
        answer = chain.invoke(
            {
                "context": context,
                "question": state["original_question"],
            }
        )
        return {"generation": answer}

    return rewrite_query, retrieve, grade_documents, generate
