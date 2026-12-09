"""CPU-only input preparation shared by the frozen-model evaluation workers."""
import argparse
import hashlib
from pathlib import Path

from cfstudy.protocol import BASE, CUTOFF, QueryCorpus, digest, prepare_tokenizer, sid_path
from recstudy.token_cache import materialize


def prompt_cache(corpus, split):
    rows = corpus.queries[split]
    fingerprint = hashlib.sha256()
    for field in (corpus.tok.backend_tokenizer.to_str(), digest(sid_path(corpus.quantizer)),
                  digest(Path('work/data') / (split + '.jsonl')), digest(__file__),
                  digest(Path(__file__).with_name('protocol.py'))):
        fingerprint.update(field.encode())
    folder = Path('work/cf/eval-prompts') / corpus.quantizer / split / fingerprint.hexdigest()

    def encode(first, last):
        texts = [corpus.instruction(row) for row in rows[first:last]]
        batch = corpus.tok(texts, add_special_tokens=False)['input_ids']
        return [(ids[-(CUTOFF - 5):], []) for ids in batch]

    return materialize(folder, encode, len(rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('quantizer', choices=('balanced', 'rqvae'))
    name = cli.parse_args().quantizer
    corpus = QueryCorpus(prepare_tokenizer(BASE, name), name, splits=('test',))
    cached = prompt_cache(corpus, 'test')
    for i, row in enumerate(corpus.queries['test']):
        if cached[i][0] != corpus.prompt(row):
            raise ValueError(f'Cached prompt differs at request {i}')
    print(f'{name}: verified all {len(cached)} cached input sequences', flush=True)
