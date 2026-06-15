"""Smoke tests — verify modules import without crashing."""


def test_imports():
    from src import indexer, retriever, tools, memory, episode_retriever, safe_tools, agent, cli

    assert indexer is not None
    assert retriever is not None
    assert tools is not None
    assert memory is not None
    assert episode_retriever is not None
    assert safe_tools is not None
    assert agent is not None
    assert cli is not None


def test_memory_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from src import memory as m

    m.init_db()
    ep_id = m.log_episode("test task", "test output")
    m.mark_accepted(ep_id, True)

    accepted = m.get_all_accepted()
    assert len(accepted) == 1
    assert accepted[0]["task"] == "test task"


def test_safe_write_no_changes(tmp_path):
    from src.safe_tools import safe_write_file

    target = tmp_path / "test.txt"
    target.write_text("hello")
    result = safe_write_file(str(target), "hello", auto_confirm=True)
    assert "No changes" in result


def test_safe_write_creates(tmp_path):
    from src.safe_tools import safe_write_file

    target = tmp_path / "new.txt"
    result = safe_write_file(str(target), "new content", auto_confirm=True)
    assert "Written" in result
    assert target.read_text() == "new content"
