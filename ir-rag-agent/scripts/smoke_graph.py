import os
import sys

from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from agent.graph import build_agent  # noqa: E402
from encoder import EXIT_L12  # noqa: E402


class FakeRetriever:
    def __init__(self):
        self.exit_mode = EXIT_L12

    def switch_to(self, mode: str) -> None:
        self.exit_mode = mode

    def invoke(self, query: str):
        return [
            Document(
                page_content="Pride and Prejudice is a novel by Jane Austen.",
                metadata={
                    "doc_id": "fake-1",
                    "title": "Pride and Prejudice",
                    "retrieval_score": 1.0,
                    "exit_mode": self.exit_mode,
                },
            )
        ]


def main() -> None:
    llm = FakeListLLM(
        responses=[
            "author of Pride and Prejudice Jane Austen",
            "yes",
            "Jane Austen wrote Pride and Prejudice.",
        ]
    )
    agent = build_agent(FakeRetriever(), llm)
    result = agent.invoke(
        {
            "original_question": "Who wrote Pride and Prejudice?",
            "rewritten_question": "",
            "retrieved_docs": [],
            "relevant_docs": [],
            "generation": "",
            "rewrite_count": 0,
            "exit_mode": EXIT_L12,
            "retrieval_ms": 0.0,
        },
        config={"configurable": {"thread_id": "smoke-graph"}},
    )
    print(f"[OK] rewritten={result['rewritten_question']}")
    print(f"[OK] retrieved={len(result['retrieved_docs'])}")
    print(f"[OK] relevant={len(result['relevant_docs'])}")
    print(f"[OK] generation={result['generation']}")


if __name__ == "__main__":
    main()
