from pathlib import Path

from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

import os
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

chatbot_markdown_path = BASE_DIR / "corpus/policy/"
chroma_db_path = BASE_DIR / "chroma_db"

def make_chunk():
    chatbot_markdown_files = [md for md in chatbot_markdown_path.glob("*.md")]

    print(chatbot_markdown_files)

    # Chunk All Markdown
    split = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=split
    )

    all_chunks = []

    for md_file in chatbot_markdown_files:
        text = md_file.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)

        for chunk in chunks:
            chunk.metadata["source"] = md_file.name

        all_chunks.append(chunks)

    if not all_chunks:
        print("No chunks produced, check that the corpus folder is deployed")
        return

    # Combine chunks from all files into a single list
    all_chunks_combined = []

    for chunks in all_chunks:
        for chunk in chunks:
            all_chunks_combined.append(chunk)

    if not all_chunks_combined:
        print("Empty List 2")
        return
    
    # Embedding and Store
    doc_embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_DOCUMENT"
    )

    vectorstore = Chroma.from_documents(
        documents=all_chunks_combined,
        embedding=doc_embeddings,
        collection_name="chatbot_docs",
        persist_directory= str(chroma_db_path)
    )

if __name__ == "__main__":
    make_chunk()