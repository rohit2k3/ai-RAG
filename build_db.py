import os

import pandas as pd
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EXCEL_PATH = os.getenv("RAG_EXCEL_PATH", "MATRIX_Hierarchy_2026-03-09.xlsx")
FAISS_DIR = os.getenv("RAG_FAISS_DIR", "faiss_db")


def build_vectorstore() -> None:
    xls = pd.ExcelFile(EXCEL_PATH)
    docs = []

    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        for _, row in df.iterrows():
            text = f"""
            Sheet: {sheet}
            Data: {row.to_dict()}
            """
            docs.append(
                Document(
                    page_content=text,
                    metadata={"sheet": sheet},
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_DIR)


if __name__ == "__main__":
    build_vectorstore()
    print(f"Saved FAISS index to: {FAISS_DIR}")
