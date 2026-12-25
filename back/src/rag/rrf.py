def _document_key(document):
    """같은 청크인지 구분하는 값.

    source는 문서 파일 경로라서 한 문서의 청크가 모두 같다. source로 구분하면 같은 문서에서
    찾은 청크가 서로 덮어써 하나만 남으므로, 청크마다 다른 chunk_id를 쓴다.
    """
    return document.metadata.get("chunk_id") or (
        document.metadata.get("source", ""),
        document.page_content,
    )


def reciprocal_rank_fusion(multi_query_documents, k=60, top_n=5):

    scores = {}
    results = {}

    for documents in multi_query_documents:
        for rank, document in enumerate(documents, start=1):
            doc_id = _document_key(document)
            score = 1 / (k + rank)

            scores[doc_id] = scores.get(doc_id, 0) + score

            results[doc_id] = document

    ranked_documents = sorted(
        results.items(), key=lambda item: scores[item[0]], reverse=True
    )

    return [document for _, document in ranked_documents[:top_n]]
