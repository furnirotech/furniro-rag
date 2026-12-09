from ai_generator import AIGenerator
from conftest import FakeLLM, completion, tool_call


class RecordingTools:
    def __init__(self):
        self.calls = []

    def execute_tool(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return "Sillón Grifo | 229.90 €"


def make_generator(llm, rounds=2):
    return AIGenerator(
        api_key="x", model="test-model", client=llm, max_tool_rounds=rounds
    )


def test_direct_answer_without_tools():
    llm = FakeLLM([completion("¡Hola!")])
    assert make_generator(llm).generate_response("hola") == "¡Hola!"
    assert llm.requests[0]["messages"][0]["role"] == "system"


def test_tool_call_then_answer():
    llm = FakeLLM(
        [
            completion(
                tool_calls=[tool_call("search_products", '{"query": "sillón azul"}')]
            ),
            completion("El Sillón Grifo cuesta 229,90 €."),
        ]
    )
    tools = RecordingTools()
    answer = make_generator(llm).generate_response(
        "sillón azul", tools=[{}], tool_manager=tools
    )

    assert answer == "El Sillón Grifo cuesta 229,90 €."
    assert tools.calls == [("search_products", {"query": "sillón azul"})]
    second = llm.requests[1]["messages"]
    assert (
        second[-2]["role"] == "assistant"
        and second[-2]["tool_calls"][0]["id"] == "call_1"
    )
    assert second[-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Sillón Grifo | 229.90 €",
    }


def test_final_call_without_tools_after_max_rounds():
    call = completion(tool_calls=[tool_call("search_products", '{"query": "x"}')])
    llm = FakeLLM([call, call, completion("Respuesta final")])
    answer = make_generator(llm, rounds=2).generate_response(
        "x", tools=[{}], tool_manager=RecordingTools()
    )
    assert answer == "Respuesta final"
    assert "tools" not in llm.requests[-1]


def test_invalid_tool_arguments_do_not_crash():
    llm = FakeLLM(
        [
            completion(tool_calls=[tool_call("search_products", "{not json")]),
            completion("Lo siento"),
        ]
    )
    answer = make_generator(llm).generate_response(
        "x", tools=[{}], tool_manager=RecordingTools()
    )
    assert answer == "Lo siento"
    assert "JSON" in llm.requests[1]["messages"][-1]["content"]


def test_gemini_thought_signature_is_sent_back():
    call = tool_call("search_products", '{"query": "x"}')
    call.extra_content = {"google": {"thought_signature": "SIG"}}
    llm = FakeLLM([completion(tool_calls=[call]), completion("ok")])
    make_generator(llm).generate_response(
        "x", tools=[{}], tool_manager=RecordingTools()
    )
    sent = llm.requests[1]["messages"][-2]["tool_calls"][0]
    assert sent["extra_content"] == {"google": {"thought_signature": "SIG"}}
