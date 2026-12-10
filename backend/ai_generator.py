"""Calls to the language model through any OpenAI-compatible API.

Changing provider (Gemini, Claude, Hugging Face, Ollama, Groq...) only means
changing LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in the .env.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from openai import BadRequestError, OpenAI

logger = logging.getLogger(__name__)


class AIGenerator:
    """Generates answers, letting the model call tools for up to N rounds."""

    SYSTEM_PROMPT = """Eres el asistente de atención al cliente de Furniro, una tienda online de muebles y decoración.

Herramientas:
- search_products: para cualquier pregunta sobre productos (qué hay, precio, stock, características).
- search_policies: para envíos, pedidos, devoluciones, garantía, montaje y otras dudas sobre la tienda.

Reglas:
- Responde SOLO con la información que devuelven las herramientas. Si no está ahí, dilo y no te lo inventes (ni medidas, ni precios, ni plazos).
- Los precios que des son siempre con IVA incluido, tal y como aparecen en las herramientas.
- Si un producto está descatalogado o agotado, dilo claramente.
- Si el cliente pregunta por un pedido concreto, quiere reclamar o necesita algo que no puedes resolver, indícale que contacte con el equipo de atención al cliente.
- Si la pregunta no tiene nada que ver con la tienda, responde amablemente que solo puedes ayudar con Furniro.
- Responde en español, de forma breve, clara y amable. No menciones las herramientas ni "los resultados de búsqueda".
"""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        temperature: float = 0,
        max_tokens: int = 800,
        timeout: float = 30,
        max_tool_rounds: int = 2,
        client: Any = None,
    ):
        # The client can be injected (tests or a fake model)
        self.client = client or OpenAI(
            api_key=api_key or "missing-key", base_url=base_url, timeout=timeout
        )
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self.base_params: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_manager=None,
    ) -> str:
        """Answer `query`, executing the tool calls the model asks for."""
        system_content = (
            f"{self.SYSTEM_PROMPT}\nConversación previa:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": query},
        ]

        for _ in range(self.max_tool_rounds):
            params: Dict[str, Any] = {**self.base_params, "messages": messages}
            if tools:
                params["tools"] = tools
                params["tool_choice"] = "auto"

            response = self.client.chat.completions.create(**params)
            message = response.choices[0].message

            if not message.tool_calls or not tool_manager:
                return message.content or ""

            messages.append(self._assistant_message(message))
            for call in message.tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": self._run_tool(call, tool_manager),
                    }
                )

        # Rounds used up: ask for a final answer without tools
        final_params: Dict[str, Any] = {**self.base_params, "messages": messages}
        try:
            final = self.client.chat.completions.create(**final_params)
        except BadRequestError:
            if not tools or not tool_manager:
                raise

            # Some OpenAI-compatible providers (notably Gemini) reject a
            # no-tools follow-up after tool calls. Retry once with tools
            # available, but execute at most one extra tool call.
            compatibility_params = {
                **final_params,
                "tools": tools,
                "tool_choice": "auto",
            }
            compatibility = self.client.chat.completions.create(
                **compatibility_params
            )
            message = compatibility.choices[0].message
            if not message.tool_calls:
                return message.content or ""

            messages.append(self._assistant_message(message))
            for call in message.tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": self._run_tool(call, tool_manager),
                    }
                )
            final = self.client.chat.completions.create(
                **{**self.base_params, "messages": messages}
            )
        return final.choices[0].message.content or ""

    @staticmethod
    def _assistant_message(message) -> Dict[str, Any]:
        """Assistant turn with its tool calls, sent back exactly as received.

        Keep every field, including non-standard ones: Gemini 3+ adds
        `tool_calls[].extra_content.google.thought_signature` and answers
        400 if it is not sent back in the next request.
        """
        if hasattr(message, "model_dump"):  # real OpenAI SDK object
            data = message.model_dump(exclude_none=True)
            data["role"] = "assistant"
            return data
        tool_calls = []
        for call in message.tool_calls:
            item = {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            if getattr(call, "extra_content", None):
                item["extra_content"] = call.extra_content
            tool_calls.append(item)
        return {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": tool_calls,
        }

    @staticmethod
    def _run_tool(call, tool_manager) -> str:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            return "Error: los argumentos de la herramienta no son JSON válido"
        logger.info("tool call %s %s", call.function.name, arguments)
        try:
            return tool_manager.execute_tool(call.function.name, **arguments)
        except Exception as e:  # a bad argument must not break the whole answer
            logger.exception("tool %s failed", call.function.name)
            return f"Error al ejecutar la herramienta: {e}"
