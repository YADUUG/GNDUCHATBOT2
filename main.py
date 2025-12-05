import os
import logging
import glob
import re
import hashlib
import numpy as np
from typing import List, Optional, Any

# --- Pydantic & FastAPI ---
from pydantic import BaseModel, Field
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# --- LangChain & RAG Core ---
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.docstore.document import Document
from langchain_core.retrievers import BaseRetriever
from langchain.prompts import PromptTemplate

# --- Scikit-Learn for TF-IDF ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- TruLens for Evaluation ---
from trulens_eval import Feedback, Tru, TruChain
from trulens_eval.feedback.provider import LiteLLM

# --- Hugging Face Transformers for Self-Hosted LLM ---
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# --- Global Variables & Configuration ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_FOLDER = "data"
CACHE_DIR = "/tmp/cache"
HF_CACHE = "/tmp/hf"
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE
os.environ["HF_MODULES_CACHE"] = HF_CACHE

retrieval_chain = None
tru = Tru()


# --- Pydantic Models ---
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]


# --- Prompt ---
UNIVERSITY_ASSISTANT_PROMPT = PromptTemplate.from_template(
    """
You are a meticulous Guru Nanak Dev University Academic Assistant.
Your task is to provide accurate, specific, and concise answers based ONLY on the provided Context.
**Instructions:**
1.  **Analyze the Context:** Carefully read the user's question and the provided context to synthesize an answer.
2.  **Extract Specifics:** If asked for a fee, number, or date, provide the EXACT information.
3.  **Handle Missing Information:** If the info is not in the context, state: "Based on the provided documents, I could not find specific information about this topic."
---
**Context:**
{context}
---
**Question:**
{input}
**Answer:**
"""
)


# --- Custom Scikit-Learn TF-IDF Retriever ---
class ScikitLearnTfidfRetriever(BaseRetriever):
    docs: List[Document]
    tfidf_vectorizer: TfidfVectorizer
    tfidf_matrix: Any
    k: int = 15

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str) -> List[Document]:
        query_vector = self.tfidf_vectorizer.transform([query])
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        top_k_indices = np.argsort(similarity_scores)[-self.k :][::-1]
        return [self.docs[i] for i in top_k_indices]


# --- Caching and Data Processing Functions ---
def get_data_hash(folder_path=DATA_FOLDER) -> str:
    hasher = hashlib.md5()
    if not os.path.exists(folder_path):
        return "no_data"
    pdf_files = sorted(glob.glob(os.path.join(folder_path, "*.pdf")))
    for pdf_file in pdf_files:
        try:
            stat = os.stat(pdf_file)
            file_info = f"{os.path.basename(pdf_file)}-{stat.st_mtime}-{stat.st_size}"
            hasher.update(file_info.encode("utf-8"))
        except FileNotFoundError:
            continue
    return hasher.hexdigest()


def get_documents_from_jsons(folder_path=DATA_FOLDER) -> List[Document]:
    """
    Reads all JSON files in a folder, formats their content into a single
    text string per file, and returns a list of LangChain Documents.
    """
    docs = []
    json_files = glob.glob(os.path.join(folder_path, "*.json"))
    logger.info(f"Found {len(json_files)} JSON files to process.")

    for json_file in json_files:
        file_name = os.path.basename(json_file)
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Convert the JSON object into a readable text format.
            # This simple method works well for most JSON structures.
            content = ""
            for key, value in data.items():
                content += f"{key}: {json.dumps(value, indent=2)}\n"

            if content.strip():
                docs.append(
                    Document(page_content=content, metadata={"source": file_name})
                )
        except Exception as e:
            logger.error(f"Error processing {file_name}: {e}")
    return docs


def initialize_rag_system():
    global retrieval_chain
    logger.info("🚀 Initializing RAG system...")

    data_hash = get_data_hash()
    cache_path = os.path.join(CACHE_DIR, f"vectorstore_{data_hash}.faiss")

    # SUGGESTION: Removed 'device: cpu' to allow defaulting to GPU for performance.
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(cache_path):
        logger.info(f"✅ Loading vector store from cache: {cache_path}")
        vectorstore = FAISS.load_local(
            cache_path, embeddings, allow_dangerous_deserialization=True
        )
        documents = get_documents_from_jsons()
    else:
        logger.warning(
            "No cache found or data has changed. Building new vector store..."
        )
        documents = get_documents_from_jsons()
        if not documents:
            logger.warning(
                "No documents found in /data folder. RAG system will be inactive."
            )
            return

        text_chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150
        ).split_documents(documents)
        logger.info(
            f"Embedding {len(text_chunks)} chunks... (This will be slow on the first run, ensure GPU is active)"
        )
        vectorstore = FAISS.from_documents(documents=text_chunks, embedding=embeddings)
        logger.info(f"💾 Saving new vector store to cache: {cache_path}")
        vectorstore.save_local(cache_path)

    # --- Chain Setup ---
    # CRITICAL CHANGE: Use a self-hosted LLM to comply with challenge rules.
    logger.info("Setting up self-hosted LLM...")
    model_id = "mistralai/Mistral-7B-Instruct-v0.2"  # Example model
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        load_in_4bit=True,  # Quantization for efficiency
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    logger.info("✅ LLM loaded successfully.")

    question_answer_chain = create_stuff_documents_chain(
        llm, UNIVERSITY_ASSISTANT_PROMPT
    )
    faiss_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 15}
    )

    # Re-build TF-IDF retriever based on the documents
    all_chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(documents)
    tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidiof_vectorizer.fit_transform(
        [doc.page_content for doc in all_chunks]
    )
    tfidf_retriever = ScikitLearnTfidfRetriever(
        docs=all_chunks,
        tfidf_vectorizer=tfidf_vectorizer,
        tfidf_matrix=tfidf_matrix,
        k=15,
    )

    ensemble_retriever = EnsembleRetriever(
        retrievers=[tfidf_retriever, faiss_retriever], weights=[0.5, 0.5]
    )
    retrieval_chain_core = create_retrieval_chain(
        ensemble_retriever, question_answer_chain
    )

    # SUGGESTION: Wrap the chain with TruLens for evaluation
    logger.info("Wrapping chain with TruLens for evaluation...")
    provider = LiteLLM()
    f_groundedness = (
        Feedback(provider.groundedness_measure_with_cot_reasons).on_input().on_output()
    )
    f_answer_relevance = Feedback(provider.relevance).on_input_output()

    tru_chain = TruChain(
        retrieval_chain_core,
        app_id="GNDU-RAG-Challenge",
        feedbacks=[f_groundedness, f_answer_relevance],
    )
    retrieval_chain = tru_chain
    logger.info("✅ RAG system with TruLens evaluation initialized successfully.")


def extract_sources_from_docs(docs: List[Document]) -> List[str]:
    return sorted(
        list(
            set(
                f"{doc.metadata.get('source', 'N/A')}, Page: {doc.metadata.get('page', 'N/A')}"
                for doc in docs
            )
        )
    )


# --- FastAPI Application ---
app = FastAPI(title="University Assistant (Self-Hosted & Evaluated)", version="5.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    initialize_rag_system()
    # Only run the dashboard locally
    if os.environ.get("SPACE_ID") is None:
        tru.run_dashboard(
            port=8502
        )  # Running on a different port to avoid conflict with FastAPI


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    if not retrieval_chain:
        raise HTTPException(status_code=503, detail="RAG system is not initialized.")
    try:
        result = await retrieval_chain.ainvoke({"input": request.question})
        answer = result.get("answer", "No answer could be generated.")
        sources = extract_sources_from_docs(result.get("context", []))
        return AnswerResponse(answer=answer, sources=sources)
    except Exception as e:
        logger.error(f"Error during RAG chain invocation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/", StaticFiles(directory="frontend", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
