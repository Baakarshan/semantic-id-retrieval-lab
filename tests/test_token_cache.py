import tempfile
from pathlib import Path
from recstudy.token_cache import materialize

def test_cache_keeps_token_boundaries_stable_order_and_uses_completed_receipt():
    pairs=[([1,3],[4]),([2],[1,2]),([8,2,1],[6]),([4,3,2],[8]),([1],[0])]
    with tempfile.TemporaryDirectory() as tmp:
        corpus=materialize(Path(tmp),lambda a,b:pairs[a:b],len(pairs))
        assert list(corpus)==pairs
        assert corpus[-1]==pairs[-1]
        assert corpus.longest(4)==sorted(pairs,key=lambda x:(len(x[0])+len(x[1]),len(x[1])),reverse=True)[:4]
        def stop(*args):
            raise RuntimeError('unexpected duplicate tokenization')
        assert list(materialize(Path(tmp),stop,len(pairs)))==pairs
