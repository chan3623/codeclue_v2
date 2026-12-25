"""여러 검색 결과를 합치는 규칙(src/rag/rrf.py)을 확인한다. 실제 AI, 검색, DB는 쓰지 않는다.

    uv run python back/manage.py test chat
"""

from django.test import SimpleTestCase
from langchain_core.documents import Document

from src.rag.rrf import reciprocal_rank_fusion


def chunk(chunk_id, source="data/raw/langgraph/streaming.mdx"):
    return Document(page_content=f"본문 {chunk_id}", metadata={"chunk_id": chunk_id, "source": source})


def ids(documents):
    return [document.metadata["chunk_id"] for document in documents]


class ReciprocalRankFusionTests(SimpleTestCase):
    def test_keeps_every_chunk_of_the_same_document(self):
        result = reciprocal_rank_fusion([[chunk("s-025"), chunk("s-026")], [chunk("s-027")]])
        self.assertCountEqual(ids(result), ["s-025", "s-026", "s-027"])

    def test_same_chunk_from_several_queries_is_merged_and_ranked_first(self):
        result = reciprocal_rank_fusion(
            [[chunk("s-001"), chunk("s-002")], [chunk("s-003"), chunk("s-002")]]
        )
        self.assertEqual(ids(result)[0], "s-002")
        self.assertEqual(len(result), 3)

    def test_top_n_limits_results(self):
        result = reciprocal_rank_fusion([[chunk(f"s-{n:03d}") for n in range(8)]], top_n=5)
        self.assertEqual(ids(result), [f"s-{n:03d}" for n in range(5)])

    def test_chunks_without_id_are_told_apart_by_content(self):
        first = Document(page_content="가", metadata={"source": "a.mdx"})
        second = Document(page_content="나", metadata={"source": "a.mdx"})
        self.assertEqual(len(reciprocal_rank_fusion([[first, second], [first]])), 2)
