from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import eval_judge  # noqa: E402

JUDGE_JSON = (
    '{"responde": true, "correcta": false, "fiel": true, "adecuada": false, '
    '"puntuacion": 2, "razon": "inventa un precio"}'
)


def make_judge(responses):
    """A LLMJudge with a scripted OpenAI-compatible client (offline)."""
    scripted = list(responses)

    def create(**params):
        content = scripted.pop(0)
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return eval_judge.LLMJudge("test", "fake", client=client)


def test_parse_judgment_accepts_plain_and_fenced_json():
    plain = eval_judge.parse_judgment(JUDGE_JSON)
    fenced = eval_judge.parse_judgment(f"```json\n{JUDGE_JSON}\n```")

    assert plain == fenced
    assert plain["puntuacion"] == 2
    assert plain["responde"] is True
    assert plain["correcta"] is False
    assert plain["fiel"] is True
    assert plain["adecuada"] is False
    assert plain["razon"] == "inventa un precio"


def test_parse_judgment_rejects_invalid_output():
    assert eval_judge.parse_judgment("no hay json aqui") is None
    assert eval_judge.parse_judgment("") is None
    assert eval_judge.parse_judgment('{"responde": true, "puntuacion": "alta"}') is None
    assert eval_judge.parse_judgment('{"responde": true, "puntuacion": 9}') is None


def test_verdict_thresholds():
    assert eval_judge.verdict(5) == "OK"
    assert eval_judge.verdict(4) == "OK"
    assert eval_judge.verdict(3) == "REGULAR"
    assert eval_judge.verdict(2) == "FALLO"
    assert eval_judge.verdict(1) == "FALLO"


def test_expected_criteria_from_dataset_fields():
    criteria = eval_judge.expected_criteria(
        {
            "debe_contener": ["8 €", "IVA"],
            "debe_contener_alguno": ["14 días", "dos semanas"],
            "debe_evitar": ["30 días"],
            "notas": "Pregunta trampa",
        }
    )

    assert "Debe mencionar: 8 €, IVA" in criteria
    assert "Debe mencionar al menos uno de: 14 días, dos semanas" in criteria
    assert "Debe evitar: 30 días" in criteria
    assert "Notas: Pregunta trampa" in criteria


def test_expected_criteria_empty_without_fields():
    assert eval_judge.expected_criteria({}) == ""


def test_judge_grades_after_retrying_invalid_output(monkeypatch):
    monkeypatch.setattr(eval_judge.time, "sleep", lambda seconds: None)
    judge = make_judge(["primero una respuesta sin JSON", JUDGE_JSON])

    judgment = judge.grade(
        {"id": "s01", "pregunta": "¿Cuánto cuesta el envío?"},
        "El envío cuesta 8 € con IVA.",
        ["pedidos-y-envios.md"],
    )

    assert judgment["puntuacion"] == 2
    assert judgment["veredicto"] == "FALLO"
    assert judgment["responde"] is True
    assert judgment["correcta"] is False


def test_judge_reports_error_when_all_attempts_fail(monkeypatch):
    monkeypatch.setattr(eval_judge.time, "sleep", lambda seconds: None)
    judge = make_judge(["sin json", "sin json", "sin json"])

    judgment = judge.grade({"id": "p01", "pregunta": "Busco una mesa"}, "respuesta", [])

    assert judgment["veredicto"] == "ERROR"
    assert judgment["puntuacion"] == 0
    assert all(judgment[key] is None for key in eval_judge.CHECK_KEYS)