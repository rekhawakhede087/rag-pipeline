from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from chatbot.loadvectors import create_qa_chain

app = FastAPI()

qa_chain = create_qa_chain()


class QueryRequest(BaseModel):
    question: str


@app.post("/chat")
def chat(request: QueryRequest):

    answer = qa_chain.invoke(request.question)

    return {
        "question": request.question,
        "answer": answer
    }



if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)