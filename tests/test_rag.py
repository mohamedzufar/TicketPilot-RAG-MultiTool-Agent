from rag.retriever import chunk_text, search_policy_docs, cache_status

def test_chunking():
    assert chunk_text('one two three',2)==['one two','three']
def test_refund_retrieval():
    result=search_policy_docs('refund damaged item within how many days',3)
    assert result['success'] and result['results']
    assert any(r['source']=='refund_policy.txt' for r in result['results'])
def test_unknown_policy_has_no_claimed_compensation_rule():
    result=search_policy_docs('guaranteed compensation amount exactly 48 hours delay',3)
    assert result['success']
    # Retriever may find adjacent shipping policy, but no compensation amount exists in the source text.
    assert not any('compensation amount' in r['text'].lower() for r in result['results'])
def test_cache_status():
    status=cache_status()
    assert status['document_chunks']>=4
