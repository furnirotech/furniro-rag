import pytest
from conftest import FakeLLM, completion
from rag_system import RAGSystem

HISTORY = "User: sillas de menos de 3cm\nAssistant: ¿Querías decir 3 metros (300 cm)?"


@pytest.fixture
def rag(test_config, fake_embedding):
    llm = FakeLLM([completion("Vale, busco con 300 cm.")])
    return RAGSystem(test_config, embedding_function=fake_embedding, llm_client=llm)


@pytest.mark.parametrize("message", ["sí", "Sí.", "¡Vale!", "OK", "dale", "Por favor"])
def test_bare_confirmation_is_expanded(message):
    expanded = RAGSystem._expand_confirmation(message, HISTORY)
    assert expanded.startswith(message)
    assert "confirma" in expanded


@pytest.mark.parametrize(
    "message", ["sí, de largo", "busco una mesa", "no", "sofás de lino"]
)
def test_other_messages_are_left_alone(message):
    assert RAGSystem._expand_confirmation(message, HISTORY) == message


def test_confirmation_without_history_is_left_alone():
    assert RAGSystem._expand_confirmation("sí", None) == "sí"
    assert RAGSystem._expand_confirmation("sí", "") == "sí"


def test_model_gets_the_note_but_history_keeps_the_original(rag):
    session_id = rag.session_manager.create_session()
    rag.session_manager.add_exchange(
        session_id, "sillas de menos de 3cm", "¿Querías decir 3 metros (300 cm)?"
    )

    rag.query("sí", session_id)

    sent = rag.ai_generator.client.requests[0]["messages"][-1]["content"]
    assert sent.startswith("sí") and "confirma" in sent

    history = rag.session_manager.get_conversation_history(session_id)
    assert "User: sí\n" in history
    assert "confirma" not in history