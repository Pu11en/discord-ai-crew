import asyncio

import pytest

from claude_discord.database.spoken_receipts import SpokenReceiptRepository, payload_hash


@pytest.mark.asyncio
async def test_parallel_same_id_reserves_one_delivery_and_survives_reopen(tmp_path):
    path = str(tmp_path / "receipts.db")
    repo = SpokenReceiptRepository(path)
    fingerprint = payload_hash(
        thread_id="110000000000000147",
        speaker_id="110000000000000042",
        text="Test this",
        mode="queue",
        source="voice",
    )
    results = await asyncio.gather(
        *[repo.reserve("herald-1", "110000000000000147", fingerprint) for _ in range(5)]
    )
    assert sum(created for _, created in results) == 1
    await repo.mark_posted("herald-1", ["110000000000000154"])
    await repo.mark_failed("herald-1", "later model error")
    saved = await SpokenReceiptRepository(path).get("herald-1")
    assert saved is not None
    assert saved.public()["status"] == "posted"
    assert saved.public()["message_ids"] == ["110000000000000154"]


@pytest.mark.asyncio
async def test_failed_receipt_is_terminal_and_payload_mismatch_is_visible(tmp_path):
    repo = SpokenReceiptRepository(str(tmp_path / "receipts.db"))
    first, created = await repo.reserve("herald-2", "110000000000000147", "hash-a")
    assert created and first.status == "accepted"
    await repo.mark_failed("herald-2", "Discord post failed")
    second, created = await repo.reserve("herald-2", "110000000000000147", "hash-b")
    assert not created and second.payload_hash == "hash-a" and second.status == "failed"
