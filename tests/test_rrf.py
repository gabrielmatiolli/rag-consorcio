from rag_consorcio.retrieve import rrf


def test_document_in_both_lists_wins():
    assert rrf([["a", "b", "c"], ["c", "d"]])[0] == "c"


def test_order_kept_within_a_single_list():
    assert rrf([["a", "b", "c"]]) == ["a", "b", "c"]


def test_ties_do_not_drop_documents():
    assert set(rrf([["a"], ["b"]])) == {"a", "b"}
