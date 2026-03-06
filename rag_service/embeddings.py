from typing import List
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_aws.embeddings.bedrock import BedrockEmbeddings
# use the community `Chroma` which includes a `persist` helper method
from langchain_community.vectorstores import Chroma
from pathlib import Path
# from dataload import FileLoader
# from chunking import chunck_documents
load_dotenv()
BASE_DIR=Path(__file__).resolve().parent.parent

## Load .env from root folder
load_dotenv(BASE_DIR / ".env")


# Read from .env
aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
region_name = os.getenv("AWS_REGION")

def embed_and_Stored_with_bedrock(chunks:List[Document], persist_dir:str="./bedrock_chroma_db",model_id: str = "amazon.titan-embed-text-v1"):
    # Create Bedrock embeddings
    # BedrockEmbeddings accepts aws_access_key_id and aws_secret_access_key
    # (or can pick them up from environment via boto3). We already load
    # AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY from .env above, so we
    # don't need to pass them explicitly. If you prefer to pass them, use
    # the correct parameter names.
    embeddings=BedrockEmbeddings(
        # aws_access_key_id=aws_access_key,
        # aws_secret_access_key=aws_secret_key,
        region_name=region_name,
        model_id=model_id
    )

    # stored in chromadb (Chroma will persist automatically on newer versions)
    vector_db=Chroma.from_documents(documents=chunks,embedding=embeddings,persist_directory=persist_dir)

    # call persist if available (older chroma versions required manual persistence)
    if hasattr(vector_db, "persist"):
        vector_db.persist()

    print(f"✅ Stored {len(chunks)} chunks in vector DB at: {persist_dir}")
    return vector_db

# Example Usage
# if __name__ =="__main__":
#     loader=FileLoader()
#     pdf_docs = loader.load_file(r"C:\Users\rekha\Documents\GEN_AI_PROJECT\AGENTIC_AI\RAG_PIPELINE\DATAHUB\sample-10-page-pdf-a4-size.pdf")
#     print("***************************************************************************************************************")
#     print(pdf_docs)
#     print("***************************************************************************************************************")
#     chunck_documents=chunck_documents(pdf_docs)
#     print(chunck_documents)
#     print("*******************************************Embeddings********************************************************************")
#     embedded=embed_and_Stored_with_bedrock(chunck_documents)
#     print(embedded)

#     data = embedded._collection.get(include=["embeddings"])

#     print("First embedding vector:")
#     print(data["embeddings"][0])

#     print("\nVector length:")
#     print(len(data["embeddings"][0]))

