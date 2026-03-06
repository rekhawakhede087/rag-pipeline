import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_aws import ChatBedrock
from langchain_aws.embeddings import BedrockEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

region_name = os.getenv("AWS_REGION")


def create_qa_chain(
        persist_dir="./bedrock_chroma_db",
        embed_model="amazon.titan-embed-text-v1",
        llm_model="anthropic.claude-3-haiku-20240307-v1:0"
):

    # Embeddings
    embeddings = BedrockEmbeddings(
        region_name=region_name,
        model_id=embed_model
    )

    # Load Vector DB
    vectordb = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # LLM
    llm = ChatBedrock(
        region_name=region_name,
        model_id=llm_model
    )

    prompt = ChatPromptTemplate.from_template(
        """
Use the context below to answer the question.

Context:
{context}

Question:
{question}
"""
    )

    # RAG Chain (LCEL)
    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain