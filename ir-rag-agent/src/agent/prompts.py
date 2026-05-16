from langchain_core.prompts import ChatPromptTemplate


REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a query optimization expert. "
                "Rewrite the user question to be more suitable for dense retrieval: "
                "remove ambiguity, expand abbreviations, highlight key entities. "
                "Output only the rewritten query, no explanation."
            ),
        ),
        ("human", "Original question: {question}\n\nRewritten query:"),
    ]
)

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Determine whether the document is relevant to the question. "
                "Reply only 'yes' or 'no'."
            ),
        ),
        ("human", "Question: {question}\n\nDocument: {document}"),
    ]
)

GRADE_BATCH_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a relevance judge. You will be given a question and a numbered "
                "list of documents. For each document, determine whether it is relevant to "
                "the question.\n\n"
                "Respond with ONLY a JSON array of strings, each either \"yes\" or \"no\", "
                "in the same order as the documents. Example: [\"yes\", \"no\", \"yes\"]\n\n"
                "Do not include any explanation or markdown formatting."
            ),
        ),
        (
            "human",
            (
                "Question: {question}\n\n"
                "Documents:\n{numbered_docs}\n\n"
                "Relevance JSON array:"
            ),
        ),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful assistant that answers questions based on the provided context. "
                "Answer based only on the context. "
                "Answer in as few words as possible. Respond with only the short answer, not a full sentence. "
                "If the context does not contain enough information, say so explicitly.\n\n"
                "Context:\n{context}"
            ),
        ),
        ("human", "{question}"),
    ]
)

SCIFACT_GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a scientific fact-checker. Based on the provided context, "
                "determine whether the claim is SUPPORTED, CONTRADICTED, or if there is "
                "NOT_ENOUGH_INFO in the context to determine.\n\n"
                "Answer with exactly one word: SUPPORT, CONTRADICT, or INSUFFICIENT.\n\n"
                "Context:\n{context}"
            ),
        ),
        ("human", "Claim: {question}"),
    ]
)
