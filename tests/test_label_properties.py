import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from src import label


@settings(deadline=None, max_examples=30)
@given(st.lists(st.integers(1, 90), min_size=2, max_size=8, unique=True),
       st.sampled_from(('valid', 'duplicate', 'missing', 'extra', 'wrong_label', 'bad_confidence')))
def test_batch_accepts_only_a_permutation_of_valid_labels(ids, case):
    rows = [{'review_id': f'{n:03}', 'rating': 5, 'image_count': 0,
             'order_minutes': n, 'text': f'第{n}条评论'} for n in ids]
    results = [{'review_id': row['review_id'], 'label': i % 2, 'confidence': 0.9}
               for i, row in enumerate(reversed(rows))]
    if case == 'duplicate':
        results[-1] = results[0]
    elif case == 'missing':
        results.pop()
    elif case == 'extra':
        results.append(results[0] | {'review_id': 'not requested'})
    elif case == 'wrong_label':
        results[0]['label'] = 0.2
    elif case == 'bad_confidence':
        results[0]['confidence'] = 1.00001

    def respond(request):
        body = json.loads(request.content)
        reviews = json.JSONDecoder().raw_decode(body['messages'][1]['content'].split('待判定评论：\n')[1])[0]
        assert reviews == rows
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({'results': results})}}]})

    async def request():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await label.call_batch(client, 'https://label.example', 'key', 'model', rows,
                                          asyncio.Semaphore(1), retries=1)

    returned = asyncio.run(request())
    if case == 'valid':
        assert {r['review_id']: r['label'] for r in returned} == {r['review_id']: r['label'] for r in results}
    else:
        assert returned == []


@settings(deadline=None, max_examples=15)
@given(st.lists(st.integers(1, 50), min_size=2, max_size=6, unique=True), st.integers(1, 4))
def test_resume_reuses_valid_rows_and_publishes_only_a_complete_table(ids, batch_size):
    rows = [{'review_id': str(n), 'rating': 5, 'image_count': 0,
             'order_minutes': 20, 'text': f'第{n}条评论'} for n in ids]
    df = pd.DataFrame(rows)
    failing_id = rows[-1]['review_id']
    failed = True
    requests = []
    probes = []

    def endpoint():
        probes.append(True)
        return 'https://label.example', 'key', 'model'

    async def batch(client, url, key, model, reviews, sem):
        requests.extend(row['review_id'] for row in reviews)
        if failed and {row['review_id'] for row in reviews} == {failing_id}:
            return []
        return [{'review_id': row['review_id'], 'label': int(row['text'].startswith('追加')),
                 'confidence': 0.9, 'reason': '细节'} for row in reviews]

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        folder = Path(directory)
        patch.setattr(label, 'LABELED', folder)
        patch.setattr(label, 'call_batch', batch)
        patch.setattr(label.httpx, 'AsyncClient', nullcontext)
        patch.setattr(label, 'resolve_endpoint', endpoint)
        published = folder / 'api_labels.csv'
        published.write_bytes(b'prior complete file')
        with pytest.raises(RuntimeError, match='缺失 1 条标签'):
            asyncio.run(label.run(df, batch_size=1, concurrency=2))
        assert published.read_bytes() == b'prior complete file'
        failed = False
        requests.clear()
        output = asyncio.run(label.run(df, batch_size=batch_size, concurrency=2))
        assert requests == [failing_id]
        assert output.review_id.tolist() == df.review_id.tolist()
        assert output.label.tolist() == [0] * len(df)
        probes.clear()
        requests.clear()
        assert asyncio.run(label.run(df.iloc[::-1], 1, 1)).review_id.tolist() == df.review_id.tolist()[::-1]
        assert not probes and not requests
        df.loc[0, 'text'] = '追加：包装描述'
        output = asyncio.run(label.run(df, 2, 1))
        assert requests == [rows[0]['review_id']]
        assert output.label.tolist() == [1, *([0] * (len(df) - 1))]


@given(st.integers(min_value=1, max_value=15))
def test_torn_checkpoint_drops_only_the_incomplete_final_record(size):
    valid = (json.dumps({'review_id': '001', 'label': 0, 'confidence': 0.9, 'reason': ''}) + '\n').encode()
    torn = b'{"reason":"' + bytes.fromhex('e58e9f') + b'xxx'
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'checkpoint.jsonl'
        path.write_bytes(valid + torn[:size])
        assert label.load_cache(path) == {'001': json.loads(valid)}
        assert path.read_bytes() == valid
