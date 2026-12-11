"""DiskCache on a real directory: round trip, atomic layout, bad entries are misses."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_decide import Decider, Decision, DiskCache, FakeProvider, YesNo

Q = YesNo(id="pos", text="Is it positive?")
KEY = "ab" + "0" * 62


async def decision() -> Decision:
    outcome = await Decider(FakeProvider(), "m").decide(Q, "great")
    assert isinstance(outcome, Decision)
    return outcome


async def test_round_trip(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    stored = await decision()
    assert cache.get(KEY) is None
    cache.put(KEY, stored)
    assert cache.path_for(KEY) == tmp_path / "cache" / "ab" / f"{KEY}.json"
    assert cache.get(KEY) == stored
    assert [p.name for p in (tmp_path / "cache" / "ab").iterdir()] == [f"{KEY}.json"]


async def test_overwrite_replaces_entry(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    first = await decision()
    cache.put(KEY, first)
    second = first.model_copy(update={"answer": "no"})
    cache.put(KEY, second)
    assert cache.get(KEY) == second


@pytest.mark.parametrize("content", [b"", b"{not json", b'{"ok": true}'])
def test_unreadable_entry_is_a_miss(tmp_path: Path, content: bytes) -> None:
    cache = DiskCache(tmp_path)
    path = cache.path_for(KEY)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    assert cache.get(KEY) is None


def test_rejects_keys_that_are_not_hex(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    for bad in ("../../etc/passwd", "AB12", "x"):
        with pytest.raises(ValueError, match="hex"):
            cache.path_for(bad)


async def test_decider_persists_across_instances(tmp_path: Path) -> None:
    first_fake, second_fake = FakeProvider(), FakeProvider()
    await Decider(first_fake, "m", cache=DiskCache(tmp_path)).decide(Q, "great")
    again = await Decider(second_fake, "m", cache=DiskCache(tmp_path)).decide(Q, "great")
    assert isinstance(again, Decision)
    assert again.cached
    assert len(first_fake.requests) == 1
    assert second_fake.requests == []
