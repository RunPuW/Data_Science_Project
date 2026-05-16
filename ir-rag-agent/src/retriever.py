import os
from typing import List

from encoder import EXIT_L10, EXIT_L10_RAW, EXIT_L12, EXIT_L12_INT8, MultiExitEncoder
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field
from pymilvus import MilvusClient


MILVUS_URI = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")
COLLECTION = os.getenv("MILVUS_COLLECTION", "open_domain_rag")


class MilvusDualExitRetriever(BaseRetriever):
    """
    Encode queries locally and search Milvus remotely.

    The vector field follows exit_mode so query and corpus vectors stay in the
    same representation space.
    """

    encoder: MultiExitEncoder = Field(exclude=True)
    client: MilvusClient = Field(exclude=True)
    exit_mode: str = EXIT_L12
    top_k: int = 5
    collection: str = COLLECTION

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def switch_to(self, mode: str) -> None:
        if mode not in (EXIT_L10, EXIT_L12, EXIT_L10_RAW, EXIT_L12_INT8):
            raise ValueError(f"Invalid mode: {mode}")
        self.exit_mode = mode

    def set_collection(self, collection_name: str) -> None:
        self.collection = collection_name
        self.client.load_collection(collection_name)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        q_vec = self.encoder.encode([query], exit_mode=self.exit_mode)
        _FIELD_MAP = {
            EXIT_L12: "vec_l12",
            EXIT_L10: "vec_l10",
            EXIT_L10_RAW: "vec_l10_raw",
            EXIT_L12_INT8: "vec_l12_int8",
        }
        anns_field = _FIELD_MAP[self.exit_mode]

        results = self.client.search(
            collection_name=self.collection,
            data=q_vec.tolist(),
            anns_field=anns_field,
            limit=self.top_k,
            output_fields=["doc_id", "title", "content"],
        )

        docs: List[Document] = []
        for hit in results[0]:
            entity = hit["entity"]
            docs.append(
                Document(
                    page_content=entity["content"],
                    metadata={
                        "doc_id": entity["doc_id"],
                        "title": entity["title"],
                        "retrieval_score": round(hit["distance"], 4),
                        "exit_mode": self.exit_mode,
                    },
                )
            )
        return docs


def build_retriever(
    encoder: MultiExitEncoder,
    top_k: int = 5,
    milvus_uri: str = MILVUS_URI,
    collection: str = COLLECTION,
) -> MilvusDualExitRetriever:
    client = MilvusClient(uri=milvus_uri)
    client.load_collection(collection)
    print(f"[OK] Milvus collection loaded: {collection}")
    return MilvusDualExitRetriever(
        encoder=encoder,
        client=client,
        top_k=top_k,
        collection=collection,
    )
