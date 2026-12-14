from typing import Dict, List, Optional, Tuple

import embeddings
from ai_generator import AIGenerator
from catalog import (
    apply_enrichment,
    load_enrichment,
    load_policy_chunks,
    load_products_from_seed,
)

from fullstack_client import FullStackClient
from search_tools import PolicySearchTool, ProductSearchTool, ToolManager
from session_manager import SessionManager
from text_utils import normalize
from vector_store import VectorStore


class RAGSystem:
    """Main orchestrator: indexing, tools, model and conversation history."""

    CONFIRMATIONS = {"si", "vale", "ok", "claro", "correcto", "eso", "dale", "adelante", "por favor", "venga", "efectivamente", "por supuesto"}

    def __init__(self, config, embedding_function=None, llm_client=None):
        self.config = config
        self.vector_store = VectorStore(
            config.CHROMA_PATH,
            embedding_function or embeddings.make_embedding_function(config),
            config.MAX_RESULTS,
            embedding_signature=embeddings.embedding_signature(config),
            max_distance=config.MAX_DISTANCE,
            max_product_results=config.MAX_PRODUCT_RESULTS,
        )
        self.ai_generator = AIGenerator(
            api_key=config.LLM_API_KEY,
            model=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_tool_rounds=config.MAX_TOOL_ROUNDS,
            client=llm_client,
        )
        self.session_manager = SessionManager(config.MAX_HISTORY)
        self.live_client = (
            FullStackClient(config.FULLSTACK_API_URL)
            if config.FULLSTACK_API_URL
            else None
        )
        self.tool_manager = ToolManager()
        self._register_tools()

    def _register_tools(self):
        # Re-created after indexing so the category list is up to date
        self.tool_manager = ToolManager()
        self.tool_manager.register_tool(
            ProductSearchTool(self.vector_store, self.live_client)
        )
        self.tool_manager.register_tool(PolicySearchTool(self.vector_store))

    def build_index(self, clear_existing: bool = False) -> Dict[str, int]:
        """(Re)index the catalog snapshot and the policies."""
        if clear_existing:
            self.vector_store.clear_all_data()
        products = load_products_from_seed(self.config.SEED_PATH)
        products = apply_enrichment(
            products, load_enrichment(self.config.ENRICHMENT_PATH)
        )
        chunks = load_policy_chunks(
            self.config.POLICIES_PATH, self.config.POLICY_CHUNK_SIZE
        )
        self.vector_store.add_products(products)
        self.vector_store.add_policy_chunks(chunks)
        self._register_tools()
        return {"products": len(products), "policy_chunks": len(chunks)}

    def query(
        self, query: str, session_id: Optional[str] = None
    ) -> Tuple[str, List[str]]:
        """Answer a customer question. Returns (answer, sources)."""
        self.tool_manager.reset_sources()
        history = (
            self.session_manager.get_conversation_history(session_id)
            if session_id
            else None
        )
        answer = self.ai_generator.generate_response(
            query=self._expand_confirmation(query, history),
            conversation_history=history,
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager,
        )
        sources = self.tool_manager.get_last_sources()
        if session_id:
            self.session_manager.add_exchange(session_id, query, answer)
        return answer, sources

    def get_catalog_stats(self) -> Dict:
        counts = self.vector_store.get_counts()
        return {**counts, "categories": self.vector_store.get_categories()}

    @staticmethod
    def _expand_confirmation(query: str, history: Optional[str]) -> str:
        """Un "sí" suelto no dice qué confirma: se le recuerda al modelo."""
        if history and normalize(query).strip(" .!¡") in RAGSystem.CONFIRMATIONS:
            return (
                f"{query} (El cliente confirma lo que le propusiste en tu último "
                "mensaje. Hazlo ahora, buscando con las herramientas si hace falta.)"
            )
        return query
