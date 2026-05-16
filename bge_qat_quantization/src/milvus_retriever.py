from typing import List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from pymilvus import MilvusClient


MILVUS_URI = "http://localhost:19530"
COLLECTION = "open_domain_rag"

EXIT_L12 = "L12"
EXIT_L10 = "L10"


class MilvusDualExitRetriever(BaseRetriever):
    """
    Retrieve from Milvus with runtime switching between L10 and L12 exits.
    Query encoding runs locally; Milvus only stores and searches vectors.
    """

    encoder: object = Field(exclude=True)
    client: object = Field(exclude=True)
    exit_mode: str = EXIT_L12
    top_k: int = 5
    collection: str = COLLECTION

    class Config:
        arbitrary_types_allowed = True

    def switch_to(self, exit_mode: str) -> None:
        assert exit_mode in (EXIT_L10, EXIT_L12)
        self.exit_mode = exit_mode

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        q_vec = self.encoder.encode([query], exit_mode=self.exit_mode)
        anns_field = "vec_l12" if self.exit_mode == EXIT_L12 else "vec_l10"

        results = self.client.search(
            collection_name=self.collection,
            data=q_vec.tolist(),
            anns_field=anns_field,
            limit=self.top_k,
            output_fields=["doc_id", "title", "content"],
        )

        docs = []
        for hit in results[0]:
            docs.append(
                Document(
                    page_content=hit["entity"]["content"],
                    metadata={
                        "doc_id": hit["entity"]["doc_id"],
                        "title": hit["entity"]["title"],
                        "retrieval_score": hit["distance"],
                        "exit_mode": self.exit_mode,
                    },
                )
            )
        return docs


def build_milvus_retriever(encoder, top_k: int = 5) -> MilvusDualExitRetriever:
    client = MilvusClient(uri=MILVUS_URI)
    client.load_collection(COLLECTION)
    return MilvusDualExitRetriever(
        encoder=encoder,
        client=client,
        top_k=top_k,
    )
