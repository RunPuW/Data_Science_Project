from typing import List, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    original_question: str
    rewritten_question: str
    retrieved_docs: List[Document]
    relevant_docs: List[Document]
    generation: str
    rewrite_count: int
    exit_mode: str
    task_type: str
    retrieval_ms: float
