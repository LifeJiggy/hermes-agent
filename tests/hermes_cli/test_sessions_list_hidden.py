"""``hermes sessions list`` keeps hidden app-native rows out by default, but ``--all`` and an explicit
``--source`` are the operator opt-in that brings them back (hosted ``bot_room`` rooms, Bot Mode chats)."""
from argparse import Namespace

import pytest

from hermes_cli import sessions_cmd


@pytest.fixture
def home(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    msg = {"role": "user", "content": "hi"}
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "room-hidden", "bot_room", hidden=True)
        seed_messages(store, "room-hidden", msg)
        seed_session(store, "gui-hidden-empty", "gui", hidden=True)
        seed_session(store, "oneshot-visible", "oneshot")
        seed_messages(store, "oneshot-visible", msg)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _listed_ids(capsys, home, **args):
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(home / "state.db") as store:
        sessions_cmd._cmd_list(Namespace(limit=50, workspace=None, **args), persistence=store)
    out = capsys.readouterr().out
    return {line.split()[-1] for line in out.splitlines()[2:] if line.strip()}


def test_default_list_still_hides_app_native_hidden_rows(home, capsys):
    listed = _listed_ids(capsys, home, source=None)
    # Hidden room/Bot Mode rows stay filtered; the visible oneshot row is automated, so the human list hides it too.
    assert listed == set()


def test_all_includes_hidden_room_and_empty_gui_sessions(home, capsys):
    assert _listed_ids(capsys, home, source=None, all=True) == {
        "room-hidden", "gui-hidden-empty", "oneshot-visible"}


def test_explicit_source_bot_room_shows_hidden_room(home, capsys):
    assert _listed_ids(capsys, home, source="bot_room") == {"room-hidden"}


def test_explicit_source_gui_shows_hidden_empty_slot(home, capsys):
    assert _listed_ids(capsys, home, source="gui") == {"gui-hidden-empty"}


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (Namespace(source=None, all=False), False),
        (Namespace(source=None, all=True), True),
        (Namespace(source="bot_room", all=False), True),
        (Namespace(source="gui"), True),
    ],
)
def test_listing_scope_opts_into_hidden_only_when_unfiltered(args, expected):
    assert sessions_cmd._listing_scope(args)["include_hidden"] is expected
