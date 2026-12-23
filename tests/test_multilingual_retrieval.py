"""Unit tests for script-aware multilingual BM25 and SQLite FTS5 hybrid indexing."""

from __future__ import annotations

from pathlib import Path

from pyrenoia.tools.retriever import (
    Document,
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    _tokenize_bm25,
    chunk_markdown_text,
)

_MULTILINGUAL_FIXTURE_ARTICLES: tuple[tuple[str, str, str], ...] = (
    (
        "voyager_1.md",
        "Voyager 1 Space Probe",
        (
            "Voyager 1 is a space probe launched by NASA in 1977. It crossed the heliopause "
            "in 2012 at roughly 121 astronomical units from the Sun."
        ),
    ),
    (
        "mont_blanc.md",
        "Mont Blanc und die Alpen",
        (
            "Der Mont Blanc ist mit einer Höhe von 4805 Metern der höchste Berg der Alpen. "
            "Der Mont-Blanc-Tunnel verbindet Frankreich und Italien."
        ),
    ),
    (
        "marie_curie.md",
        "Marie Curie et la radioactivité",
        (
            "Marie Curie a reçu deux prix Nobel pour ses recherches sur la radioactivité "
            "et la découverte du polonium et du radium."
        ),
    ),
    (
        "alexandria.md",
        "Bibliotheca Alexandrina",
        (
            "Eratosthenes praefectus Bibliothecae Alexandrinae circumferentiam Terrae "
            "stadia circiter ducenta quinquaginta milia aestimavit."
        ),
    ),
    (
        "archimedes.md",
        "Ἀρχιμήδης ὁ Συρακούσιος",
        "Ἀρχιμήδης ἔγραψε τὸ ἔργον Κύκλου μέτρησις περὶ τοῦ λόγου τῆς περιμέτρου πρὸς τὴν διάμετρον.",
    ),
    (
        "al_khwarizmi.md",
        "محمد بن موسى الخوارزمي",
        "ألف الخوارزمي كتاب المختصر في حساب الجبر والمقابلة الذي أسس علم الجبر الحديث.",
    ),
    (
        "aryabhata.md",
        "आर्यभटः तथा आर्यभटीयम्",
        "आर्यभटः प्राचीनभारतस्य महान् गणितज्ञः आसीत्। आर्यभटीयम् ग्रन्थे बहवः श्लोकाः सन्ति।",
    ),
    (
        "lhasa.md",
        "ལྷ་ས་དང་པོ་ཏ་ལ།",
        "ལྷ་སའི་མཚོ་ངོས་མཐོ་ཚད་སྨི་སུམ་སྟོང་དྲུག་བརྒྱ་ལྷག་ཡོད། པོ་ཏ་ལ་ནི་ལོ་རྒྱུས་རང་བཞིན་གྱི་ཕོ་བྲང་ཞིག་རེད།",
    ),
    (
        "yangtze.md",
        "长江与中国水系",
        "长江全长约6300公里，发源于青藏高原唐古拉山脉各拉丹冬峰西南侧。",
    ),
)

_LANG_QUERIES: tuple[tuple[str, str], ...] = (
    ("Voyager 1 Space Probe", "Voyager heliopause astronomical units"),
    ("Mont Blanc und die Alpen", "Höhe Mont Blanc Tunnel"),
    ("Marie Curie et la radioactivité", "Marie Curie prix Nobel radium"),
    ("Bibliotheca Alexandrina", "Eratosthenes circumferentiam stadia"),
    ("Ἀρχιμήδης ὁ Συρακούσιος", "Ἀρχιμήδης κύκλου μέτρησις"),
    ("محمد بن موسى الخوارزمي", "الخوارزمي الجبر والمقابلة"),
    ("आर्यभटः तथा आर्यभटीयम्", "आर्यभटः आर्यभटीयम् श्लोकाः"),
    ("ལྷ་ས་དང་པོ་ཏ་ལ།", "ལྷ་སའི་མཚོ་ངོས་མཐོ་ཚད"),
    ("长江与中国水系", "长江全长多少公里发源"),
)


def _write_fixture_library(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, title, body in _MULTILINGUAL_FIXTURE_ARTICLES:
        (out_dir / filename).write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return out_dir


def test_script_aware_tokenizer_non_empty_all_scripts() -> None:
    samples = [
        "Höhe Mont Blanc",
        "Ἀρχιμήδης πολύτροπον",
        "الخوارزمي الجبر",
        "आर्यभटः श्लोकाः",
        "ལྷ་ས་དང་པོ་ཏ་ལ།",
        "长江全长约6300公里",
    ]
    for s in samples:
        toks = _tokenize_bm25(s, drop_stopwords=True, include_folded=True)
        assert len(toks) >= 2, f"Expected >=2 tokens for {s!r}, got {toks}"
    zh_toks = _tokenize_bm25("长江全长", drop_stopwords=True)
    assert "长江" in zh_toks and "全长" in zh_toks
    bo_toks = _tokenize_bm25("ལྷ་ས་མཐོ་ཚད།", drop_stopwords=True)
    assert "ལྷ" in bo_toks and "ལྷས" in bo_toks


def test_in_memory_bm25_top1_all_9_languages() -> None:
    docs = [
        Document(doc_id=f"d{i:03d}", title=title, text=body)
        for i, (_fn, title, body) in enumerate(_MULTILINGUAL_FIXTURE_ARTICLES, start=1)
    ]
    ret = InMemoryBM25Retriever(docs)
    for expected_title, query in _LANG_QUERIES:
        hits = ret.search(query, k=3)
        assert hits, f"No BM25 hits for query {query!r}"
        assert hits[0].title == expected_title, (
            f"Query {query!r}: got {hits[0].title!r}, want {expected_title!r}"
        )


def test_sqlite_fts5_hybrid_index_top1_all_9_languages(tmp_path: Path) -> None:
    fixture_dir = _write_fixture_library(tmp_path / "fixture_md")
    idx_dir = tmp_path / "fixture_idx"
    idx = HybridMarkdownIndex(idx_dir, embedder=None)
    try:
        stats = idx.index_markdown_directory(fixture_dir, chunk_chars=1000, english_only=False)
        assert stats["docs"] == len(_MULTILINGUAL_FIXTURE_ARTICLES)
        assert stats["chunks"] >= len(_MULTILINGUAL_FIXTURE_ARTICLES)
        meta = idx.load_meta()
        assert meta["docs"] == len(_MULTILINGUAL_FIXTURE_ARTICLES)

        for expected_title, query in _LANG_QUERIES:
            hits = idx.search(query, k=3)
            assert hits, f"No FTS5 hits for query {query!r}"
            assert hits[0].title == expected_title, (
                f"FTS5 query {query!r}: got {hits[0].title!r}, want {expected_title!r}"
            )
    finally:
        idx.close()


def test_multilingual_sentence_chunking() -> None:
    zh_text = ("长江发源于青藏高原唐古拉山脉。" * 40).strip()
    chunks = chunk_markdown_text(zh_text, chunk_chars=120, overlap_chars=20)
    assert len(chunks) >= 3
    assert chunks[0][2].endswith("。")
