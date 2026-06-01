import logging

from retrieval.reranker import rerank_documents

logger = logging.getLogger(__name__)


def rerank_documents_stage(query, documents, top_k, rerank_k=None):
    """Rerank retrieved documents with the existing CrossEncoder reranker."""

    candidate_k = rerank_k or top_k

    reranked_documents = rerank_documents(
        query=query,
        documents=documents,
        top_k=candidate_k,
    )

    logger.info(
        "Reranked %s input documents using rerank_k=%s; final top_k remains %s.",
        len(documents or []),
        candidate_k,
        top_k,
    )
    print(
        "[retrieval_counts] "
        f"rerank_k={candidate_k} | reranked={len(reranked_documents)} | final_top_k={top_k}"
    )

    return reranked_documents


def rerank(query, documents, top_k=4):
    """Backward-compatible alias for the rerank stage."""

    return rerank_documents_stage(
        query=query,
        documents=documents,
        top_k=top_k,
    )
