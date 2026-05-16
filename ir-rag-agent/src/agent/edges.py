from agent.state import AgentState


MAX_REWRITE = 2


def decide_after_grade(state: AgentState) -> str:
    has_relevant = len(state.get("relevant_docs", [])) > 0
    over_limit = state.get("rewrite_count", 0) >= MAX_REWRITE
    if has_relevant or over_limit:
        return "generate"
    return "rewrite"
