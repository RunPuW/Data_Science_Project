from pymilvus import DataType, MilvusClient


MILVUS_URI = "http://localhost:19530"
COLLECTION = "open_domain_rag"
DIM = 768


def main() -> None:
    client = MilvusClient(uri=MILVUS_URI)

    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
        print(f"Dropped existing collection: {COLLECTION}")

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)

    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("title", DataType.VARCHAR, max_length=512)
    schema.add_field("content", DataType.VARCHAR, max_length=2000)
    schema.add_field("vec_l12", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("vec_l10", DataType.FLOAT_VECTOR, dim=DIM)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vec_l12",
        index_type="FLAT",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="vec_l10",
        index_type="FLAT",
        metric_type="IP",
    )

    client.create_collection(
        collection_name=COLLECTION,
        schema=schema,
        index_params=index_params,
    )

    print(f"Collection '{COLLECTION}' created.")
    print(client.describe_collection(COLLECTION))


if __name__ == "__main__":
    main()
