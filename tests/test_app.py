from streamlit.testing.v1 import AppTest

from src import core


def test_chat_followup_reset_and_abstention(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "DB", tmp_path / "index")
    monkeypatch.setattr(core, "LOGS", tmp_path / "logs")
    app = AppTest.from_file(str(core.BASE / "app.py")).run()
    assert not app.exception and not app.error

    app.radio[0].set_value("Local").run()
    app.chat_input[0].set_value("How do I connect to VPN from home?").run()
    assert not app.exception and not app.error
    assert any("**Answer**" in element.value and "Engineering-Remote" in element.value for element in app.markdown)

    app.chat_input[0].set_value("What if that does not work?").run()
    assert any("**Answer**" in element.value and "Restart the VPN client" in element.value for element in app.markdown)
    assert any(expander.label == "Sources consulted" for expander in app.expander)

    next(button for button in app.button if button.label == "Start new topic").click().run()
    assert not app.chat_message
    app.chat_input[0].set_value("What is the cafeteria lunch menu?").run()
    assert not app.exception and not app.error
    assert any("**Answer**" in element.value and "IT service desk" in element.value for element in app.markdown)
