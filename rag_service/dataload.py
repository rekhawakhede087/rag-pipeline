from langchain_community.document_loaders import CSVLoader,PyPDFLoader,TextLoader,Docx2txtLoader
import os
from typing import List,Dict
import pandas as pd
from langchain_core.documents import Document




class FileLoader:
    def load_file(self,filepath:str)->List[Document]:
        """Detect the file type and load using langchain cummunity loaders"""
        file_path=filepath.lower()
        if file_path.endswith(".pdf"):
            loader=PyPDFLoader(file_path)
            return loader.load()
        
        elif file_path.endswith(".txt"):
            loader=TextLoader(file_path)
            return loader.load()
        elif file_path.endswith(".csv"):
            loader=CSVLoader(file_path)
            return loader.load()
        elif file_path.endswith(".docx"):
            loader=Docx2txtLoader(file_path)
            return loader.load()
        
        else:
            raise ValueError(f"Unsupported file type: {file_path}")


# # Example Usage
# if __name__ =="__main__":
#     loader=FileLoader()
#     pdf_docs = loader.load_file(r"C:\Users\rekha\Documents\GEN_AI_PROJECT\AGENTIC_AI\RAG_PIPELINE\DATAHUB\sample-10-page-pdf-a4-size.pdf")
#     print(pdf_docs)