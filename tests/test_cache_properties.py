import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import pytest
from hypothesis import given, strategies as st

from scripts import run_all


@given(st.binary(min_size=1, max_size=50), st.sampled_from(('source', 'product', 'missing', 'force')))
def test_only_complete_unchanged_runs_are_reused(contents, change):
    with TemporaryDirectory() as temp, pytest.MonkeyPatch.context() as patch:
        root = Path(temp)
        source = root / 'data/raw_reviews.csv'
        product = root / 'outputs/test.bin'
        source.parent.mkdir()
        source.write_bytes(contents)
        (root / 'requirements.txt').touch()
        patch.setattr(run_all, 'ARTIFACTS', ('outputs/test.bin',))
        patch.setattr(run_all, 'CHECKPOINT', 'outputs/checkpoint')
        count = 0

        def build():
            nonlocal count
            count += 1
            product.write_bytes(source.read_bytes())
            (product.parent / 'checkpoint').touch()

        assert run_all.ensure_artifacts(root, build)
        assert not run_all.ensure_artifacts(root, build)
        if change in ('source', 'product'):
            path = source if change == 'source' else product
            status = path.stat()
            path.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
            os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
        elif change == 'missing':
            product.unlink()
        assert run_all.ensure_artifacts(root, build, force=change == 'force')
        assert count == 2
        assert product.read_bytes() == source.read_bytes()
        assert not run_all.ensure_artifacts(root, build)


def test_failed_build_does_not_certify_partial_outputs(tmp_path, monkeypatch):
    (tmp_path / 'requirements.txt').touch()
    monkeypatch.setattr(run_all, 'ARTIFACTS', ('outputs/a', 'outputs/b'))
    monkeypatch.setattr(run_all, 'CHECKPOINT', 'outputs/checkpoint')
    outputs = tmp_path / 'outputs'

    def complete():
        for name in ('a', 'b', 'checkpoint'):
            (outputs / name).write_text('complete', encoding='utf-8')

    def fail():
        (outputs / 'a').write_text('partial', encoding='utf-8')
        raise OSError('interrupted')

    assert run_all.ensure_artifacts(tmp_path, complete)
    with pytest.raises(OSError, match='interrupted'):
        run_all.ensure_artifacts(tmp_path, fail, force=True)
    assert not (outputs / '.run_all.json').exists()
    assert run_all.ensure_artifacts(tmp_path, complete)
    assert (outputs / 'a').read_text(encoding='utf-8') == 'complete'


def test_concurrent_replays_commit_one_complete_run(tmp_path, monkeypatch):
    (tmp_path / 'requirements.txt').touch()
    monkeypatch.setattr(run_all, 'ARTIFACTS', ('outputs/model',))
    monkeypatch.setattr(run_all, 'CHECKPOINT', 'outputs/checkpoint')
    barrier = Barrier(2)

    def build():
        (tmp_path / run_all.CHECKPOINT).touch()
        (tmp_path / run_all.ARTIFACTS[0]).write_text('trained', encoding='utf-8')

    def run(_):
        barrier.wait(timeout=5)
        return run_all.ensure_artifacts(tmp_path, build)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, range(2))) == [False, True]
    assert (tmp_path / run_all.ARTIFACTS[0]).read_text(encoding='utf-8') == 'trained'
