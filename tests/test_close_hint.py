"""The close hint: a session told to close out must be able to do it itself."""

from __future__ import annotations

from claude_discord.close_hint import build_close_hint


def test_hint_names_the_endpoint_the_thread_and_the_actor():
    hint = build_close_hint(thread_id=555, actor_id=42)
    assert "/api/threads/555/close" in hint
    assert '"actor": "42"' in hint
    assert "$CCDB_API_SECRET" in hint


def test_hint_says_it_only_applies_when_asked():
    hint = build_close_hint(thread_id=1, actor_id=2)
    assert "asks you to close" in hint
    assert "nothing is deleted" in hint.lower()


def test_hint_is_small_enough_to_inject_every_turn():
    assert len(build_close_hint(thread_id=1, actor_id=2)) < 1400


def test_hint_asks_for_a_save_point_with_the_close():
    hint = build_close_hint(thread_id=1, actor_id=2)
    assert '"wrap_up"' in hint


def test_hint_says_how_to_close_another_session_by_name():
    """Casey says "close the <name> session" from another thread; the hint must
    tell the agent how to find it (name, tag or folder) and close it with their
    authority, so the rule does not live only in a personal rulebook."""
    hint = build_close_hint(thread_id=1, actor_id=42)
    assert "/api/sessions" in hint
    assert "thread_name" in hint
    assert "voice_label" in hint
    assert "working_dir" in hint
    assert "/api/threads/<id>/close" in hint
    assert "two match" in hint
    # The same actor carries their authority to the other thread.
    assert hint.count('"actor": "42"') == 2


def test_hint_only_offers_to_close_finished_looking_sessions():
    hint = build_close_hint(thread_id=1, actor_id=2)
    assert "offer" in hint.lower()
    assert "finished" in hint.lower()
