import logging
import uuid

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM


logger = logging.getLogger(__name__)


class IRRAGAgentLM(LM):
    """
    Wrap the IR RAG Agent as an lm-eval v0.4 LM.

    Only generate_until tasks are supported. Models without logits/logprobs
    cannot support loglikelihood, loglikelihood_rolling, or multiple-choice
    tasks in lm-eval.
    """

    def __init__(self, agent, exit_mode: str = "L12"):
        super().__init__()
        self.agent = agent
        self.exit_mode = exit_mode

    @property
    def tokenizer_name(self) -> str:
        return f"IRRAGAgent-{self.exit_mode}"

    def generate_until(self, requests: list[Instance]) -> list[str]:
        results = []
        for req in requests:
            context_str = req.args[0]
            gen_kwargs = req.args[1] if len(req.args) > 1 else {}
            stop_sequences = gen_kwargs.get("until", [])

            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}

            try:
                result = self.agent.invoke(
                    {
                        "original_question": context_str,
                        "rewritten_question": "",
                        "retrieved_docs": [],
                        "relevant_docs": [],
                        "generation": "",
                        "rewrite_count": 0,
                        "exit_mode": self.exit_mode,
                        "retrieval_ms": 0.0,
                    },
                    config=config,
                )
                answer = result.get("generation", "")
            except Exception as exc:
                logger.warning("Agent failed on %r | %s", context_str[:50], exc)
                answer = ""

            for stop in stop_sequences:
                if stop in answer:
                    answer = answer[: answer.index(stop)]

            results.append(answer.strip())
        return results

    def loglikelihood(self, requests):
        raise NotImplementedError("IRRAGAgentLM: loglikelihood not supported.")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("IRRAGAgentLM: loglikelihood_rolling not supported.")
