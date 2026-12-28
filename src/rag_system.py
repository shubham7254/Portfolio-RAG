import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from rank_bm25 import BM25Okapi

# Load API keys
load_dotenv('secrets.txt')
load_dotenv()  # fallback to .env

VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "vectorstore")
RESUME_SOURCE = "documents/Resume.pdf"

UNAVAILABLE_MESSAGE = (
    "Sorry, I can't answer right now. Please try again later, "
    "or contact Shubham directly through the contact form."
)


class RAGSystem:
    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set. "
                "Please add it to your environment or secrets.txt file."
            )

        # Groq retired llama-3.1-8b-instant on 2026-08-16; this is its suggested replacement.
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        llm_options = {}
        if model.startswith("openai/gpt-oss"):
            # These models reason before answering; keep that short for a chat widget.
            llm_options["reasoning_effort"] = "low"
        self.llm = ChatGroq(
            api_key=groq_api_key, model=model, temperature=0.1, **llm_options
        )

        doc_path = os.path.join(VECTORSTORE_DIR, "documents.json")
        if not os.path.exists(doc_path):
            raise FileNotFoundError(
                f"Vectorstore file not found: '{doc_path}'. "
                "Expected documents.json in vectorstore directory."
            )

        with open(doc_path, "r") as f:
            self.documents = json.load(f)

        # The resume is short, so every answer gets all of it; the rest is searched
        self.resume = "\n".join(
            doc["text"] for doc in self.documents if doc["source"] == RESUME_SOURCE
        )
        self.reports = [doc for doc in self.documents if doc["source"] != RESUME_SOURCE]

        # Build BM25 index over the reports
        tokenized_corpus = [doc["text"].lower().split() for doc in self.reports]
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"✅ Loaded the resume and {len(self.reports)} report chunks")

        # Prompt 1: extract search keywords from the user question (tiny call)
        self.keyword_prompt = PromptTemplate(
            template="""Extract 6-10 specific search keywords from this question that would \
help find relevant information in a resume or portfolio.
Return ONLY the keywords separated by spaces, nothing else.

Question: {question}
Keywords:""",
            input_variables=["question"],
        )

        # Prompt 2: answer using retrieved context
        self.answer_prompt = PromptTemplate(
            template="""You are a smart AI assistant on a personal portfolio website. \
A visitor is asking about the person who owns this portfolio.

Use only the resume and the extracts below, from project reports and research, \
to give a helpful, accurate answer.

Resume:
{resume}

Extracts:
{context}

Visitor's question: {question}

Guidelines:
- Answer in a natural, confident tone (e.g. "He has..." or "They have...")
- Synthesize information into a coherent answer — don't just bullet-point raw facts
- State only what the resume or extracts say. Never add users, clients, dates, results or tools they don't mention
- "Production" work means jobs in the resume. Course projects are not production systems
- Reports describe team projects and cite other people's work, so don't credit all of it to this person
- Write plain text without Markdown, in at most 120 words
- Do NOT mention document names, file names, or where the info came from
- Do NOT reproduce code snippets unless directly asked about code
- If they don't answer the question, say so briefly and suggest the contact form
- Keep the answer focused and conversational — suitable for a chat widget

Answer:""",
            input_variables=["resume", "context", "question"],
        )

    def _expand_and_retrieve(self, question: str, k: int = 6):
        """
        Two-step semantic retrieval:
        1. LLM expands the question into domain-specific keywords (~100 tokens)
        2. BM25 retrieves top-k chunks using those keywords
        """
        # Step 1: semantic query expansion via LLM
        keyword_prompt = self.keyword_prompt.format(question=question)
        keywords_response = self.llm.invoke(keyword_prompt)
        expanded_query = keywords_response.content.strip()

        # Step 2: BM25 retrieval with expanded keywords
        tokenized_query = expanded_query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.reports[i] for i in top_k]

    def query(self, question: str) -> dict:
        """
        Full RAG pipeline:
          question → LLM keyword expansion → BM25 retrieval → LLM answer
        Total tokens per request: ~200 (expansion) + ~3000 (answer) = ~3200
        Well under Groq free tier 12K TPM limit.
        """
        try:
            relevant_docs = self._expand_and_retrieve(question)
            context = "\n\n---\n\n".join(doc["text"] for doc in relevant_docs)
            answer_prompt = self.answer_prompt.format(
                resume=self.resume, context=context, question=question
            )
            response = self.llm.invoke(answer_prompt)

            sources = []
            seen = set()
            resume_doc = {"source": RESUME_SOURCE, "page": "0"}
            for doc in [resume_doc, *relevant_docs]:
                key = os.path.basename(doc["source"])
                if key not in seen:
                    seen.add(key)
                    sources.append({"source": doc["source"], "page": doc["page"]})
                if len(sources) == 3:
                    break

            return {
                "answer": response.content,
                "sources": sources,
                "status": "success",
            }
        except Exception as e:
            # Log the details; never show them to visitors.
            print(f"❌ RAG query failed: {e}")
            return {
                "answer": UNAVAILABLE_MESSAGE,
                "sources": [],
                "status": "error",
            }

    def get_available_documents(self) -> list:
        """Return unique document names from the vectorstore."""
        return list(
            {os.path.basename(doc["source"]) for doc in self.documents}
        )
