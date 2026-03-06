from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
from dataload import FileLoader

def chunck_documents(documents:List[Document],chunk_size:int=500,chunk_overlap:int=100)->List[Document]:
    """split the loaded doc into smaller chunks using recursivetextsplitter
    parameters : documents:list of langchain document object
    chunk_size:max charectors per chunks
    chunk_overlap:overlap between chuncks
    return list of smaller chunks documents"""
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)

    #this automatically return the split documents
    chunks=text_splitter.split_documents(documents)
    return chunks
    



