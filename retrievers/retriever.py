from retrievers.vectorstore import Vectorstore_backed_retriever
from retrievers.compression import create_compression_retriever
from retrievers.cohere_rerank import CohereRerank_retriever
from config.config import list_retriever_types

def create_retriever(
    vector_store,
    embeddings,
    retriever_type="Contextual compression",
    base_retriever_search_type="similarity",
    base_retriever_k=16,
    compression_retriever_k=20,
    cohere_api_key="",
    cohere_model="rerank-multilingual-v2.0",
    cohere_top_n=10,
):
    """
    Create a retriever based on the specified type.
    """
    base_retriever = Vectorstore_backed_retriever(
        vectorstore=vector_store,
        search_type=base_retriever_search_type,
        k=base_retriever_k,
        score_threshold=None,
    )

    if retriever_type == list_retriever_types[0]:  # Cohere reranker
        return CohereRerank_retriever(
            base_retriever=base_retriever,
            cohere_api_key=cohere_api_key,
            cohere_model=cohere_model,
            top_n=cohere_top_n,
        )
    elif retriever_type == list_retriever_types[1]:  # Contextual compression
        return create_compression_retriever(
            embeddings=embeddings,
            base_retriever=base_retriever,
            k=compression_retriever_k,
        )
    elif retriever_type == list_retriever_types[2]:  # Vectorstore backed retriever
        return base_retriever
    else:
        raise ValueError("Invalid retriever type")
    
    