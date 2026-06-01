import logging

from retrieval.hybrid_retriever import hybrid_retrieve

logger = logging.getLogger(__name__)


def retrieve_documents(
    query,
    vector_store,
    chunks,
    top_k,
    retrieve_k=None,
):
    """Retrieve candidate documents with the existing hybrid retriever."""

    candidate_k = retrieve_k or top_k

    documents = hybrid_retrieve(
        question=query,
        vector_store=vector_store,
        chunks=chunks,
        top_k=candidate_k,
    )

    logger.info(
        "Retrieved %s candidate documents using retrieve_k=%s; final top_k remains %s.",
        len(documents),
        candidate_k,
        top_k,
    )
    print(
        "[retrieval_counts] "
        f"retrieve_k={candidate_k} | retrieved={len(documents)} | final_top_k={top_k}"
    )

    return documents


def retrieve(query, vector_store, chunks, top_k):
    """Backward-compatible alias for the retrieve stage."""

    return retrieve_documents(
        query=query,
        vector_store=vector_store,
        chunks=chunks,
        top_k=top_k,
    )
