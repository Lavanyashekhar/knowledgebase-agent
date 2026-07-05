"""
agent.py
--------
Loads the persisted Chroma vector store and answers questions using a local
Ollama LLM, grounded only in the retrieved company document chunks.

If nothing relevant is found above the similarity threshold, the agent says
so instead of guessing - this keeps it honest and avoids hallucinated answers.
"""

from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the
company document excerpts provided below. If the excerpts don't contain enough
information to answer confidently, say "I couldn't find this in the knowledge base"
instead of guessing or using outside knowledge.

Always be concise and cite the source filename(s) you used at the end of your answer.

Document excerpts:
{context}

Question: {question}

Answer:"""


class KnowledgeBaseAgent:
    def __init__(
        self,
        persist_dir: str = "vector_store",
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        top_k: int = 4,
        similarity_threshold: float = 0.35,
    ):
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name="company_knowledge_base",
        )
        self.llm = OllamaLLM(model=llm_model, temperature=0.1)
        self.prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
        self.top_k = top_k
        # Chroma's default distance is smaller-is-more-similar; we convert to a
        # similarity score internally when filtering.
        self.similarity_threshold = similarity_threshold

    def retrieve(self, question: str):
        """Return relevant chunks with their similarity scores."""
        results = self.vector_store.similarity_search_with_relevance_scores(
            question, k=self.top_k
        )
        # results: list of (Document, score) where higher score = more relevant
        relevant = [(doc, score) for doc, score in results if score >= self.similarity_threshold]
        return relevant

    def ask(self, question: str) -> dict:
        relevant = self.retrieve(question)

        if not relevant:
            return {
                "answer": "I couldn't find this in the knowledge base. Try rephrasing, "
                          "or check that the relevant document has been ingested.",
                "sources": [],
            }

        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc, _ in relevant
        )

        chain = self.prompt | self.llm
        answer = chain.invoke({"context": context, "question": question})

        sources = sorted(set(doc.metadata.get("source", "unknown") for doc, _ in relevant))
        return {"answer": answer, "sources": sources}
