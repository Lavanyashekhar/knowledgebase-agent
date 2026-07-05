"""
Tests for agent.py - retrieval filtering and answer assembly logic.

KnowledgeBaseAgent.__init__ connects to a real Ollama server, which isn't
available in a plain test run. Instead of instantiating the class normally,
these tests build a bare instance (object.__new__) and set only the
attributes retrieve()/ask() actually depend on, then substitute fake/mock
objects for vector_store and llm. This lets us fully test the filtering and
prompting LOGIC without needing Ollama running.
"""

import sys
import os
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import KnowledgeBaseAgent, SYSTEM_PROMPT
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


def make_bare_agent(max_distance=0.75, top_k=4):
    """Construct a KnowledgeBaseAgent without running __init__ (avoids needing Ollama)."""
    agent = object.__new__(KnowledgeBaseAgent)
    agent.max_distance = max_distance
    agent.top_k = top_k
    agent.prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
    return agent


def test_retrieve_filters_out_results_above_max_distance():
    agent = make_bare_agent(max_distance=0.5)
    agent.vector_store = MagicMock()
    agent.vector_store.similarity_search_with_score.return_value = [
        (Document(page_content="relevant chunk", metadata={"source": "a.txt"}), 0.2),
        (Document(page_content="borderline chunk", metadata={"source": "b.txt"}), 0.5),
        (Document(page_content="irrelevant chunk", metadata={"source": "c.txt"}), 1.3),
    ]

    results = agent.retrieve("some question")

    assert len(results) == 2  # only distance <= 0.5 kept
    sources = [doc.metadata["source"] for doc, _ in results]
    assert "a.txt" in sources
    assert "b.txt" in sources
    assert "c.txt" not in sources


def test_retrieve_returns_empty_when_nothing_relevant():
    agent = make_bare_agent(max_distance=0.3)
    agent.vector_store = MagicMock()
    agent.vector_store.similarity_search_with_score.return_value = [
        (Document(page_content="unrelated", metadata={"source": "x.txt"}), 1.8),
    ]

    results = agent.retrieve("unrelated question")
    assert results == []


def test_ask_returns_fallback_message_when_no_relevant_chunks():
    agent = make_bare_agent()
    agent.vector_store = MagicMock()
    agent.vector_store.similarity_search_with_score.return_value = []
    agent.llm = MagicMock()

    result = agent.ask("What is the capital of France?")

    assert "couldn't find" in result["answer"].lower()
    assert result["sources"] == []
    # The LLM should NOT have been called at all when there's no relevant context
    agent.llm.invoke.assert_not_called()


def test_ask_builds_context_and_returns_sources():
    agent = make_bare_agent(max_distance=0.5)
    agent.vector_store = MagicMock()
    agent.vector_store.similarity_search_with_score.return_value = [
        (Document(page_content="Employees get 20 days annual leave.",
                   metadata={"source": "leave_policy.txt"}), 0.1),
    ]
    # Fake LLM: the prompt|llm chain calls .invoke(); simulate that on the prompt object
    agent.llm = MagicMock()
    agent.prompt = MagicMock()
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = "Employees get 20 days of annual leave per year."
    agent.prompt.__or__ = MagicMock(return_value=fake_chain)

    result = agent.ask("How many annual leave days do employees get?")

    assert "20 days" in result["answer"]
    assert result["sources"] == ["leave_policy.txt"]
    fake_chain.invoke.assert_called_once()


def test_ask_deduplicates_and_sorts_sources():
    agent = make_bare_agent(max_distance=0.5)
    agent.vector_store = MagicMock()
    agent.vector_store.similarity_search_with_score.return_value = [
        (Document(page_content="chunk 1", metadata={"source": "z_policy.txt"}), 0.1),
        (Document(page_content="chunk 2", metadata={"source": "a_policy.txt"}), 0.2),
        (Document(page_content="chunk 3", metadata={"source": "z_policy.txt"}), 0.3),  # duplicate source
    ]
    agent.prompt = MagicMock()
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = "Some answer."
    agent.prompt.__or__ = MagicMock(return_value=fake_chain)
    agent.llm = MagicMock()

    result = agent.ask("some question")

    # Sources should be deduplicated (z_policy.txt appears once) and sorted alphabetically
    assert result["sources"] == ["a_policy.txt", "z_policy.txt"]
