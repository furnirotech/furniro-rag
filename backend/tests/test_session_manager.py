from session_manager import SessionManager


def test_history_keeps_last_six_exchanges():
    sm = SessionManager(6)
    sid = sm.create_session()
    for i in range(8):
        sm.add_exchange(sid, f"pregunta {i}", f"respuesta {i}")
    history = sm.get_conversation_history(sid)
    assert "pregunta 1" not in history
    assert "pregunta 2" in history
    assert "pregunta 7" in history
