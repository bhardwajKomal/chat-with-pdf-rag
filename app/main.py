from fastapi import FastAPI, UploadFile, File
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os, shutil
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
model = ChatGroq(
    model="llama-3.1-8b-instant"
)

class chatRequest(BaseModel):
    question: str

prompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant.

        Answer the question ONLY using the provided context.

        If the answer is not present in the context, say:
        "I couldn't find that information in the document."

        Context:
        {context}

        Question:
        {question}
    """)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/uploadfile")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = text_splitter.split_documents(documents)
# 
    embeddings = HuggingFaceEmbeddings(
       model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="db"
    )
    # results = vector_store.similarity_search(
    #     query="What frontend technologies does Komal know?",
    #     k=2
    # )

    # for doc in results:
    #     print("=" * 50)
    #     print(doc.page_content)
    #     print(doc.metadata)
    # print("Vector store created successfully")
    return {
            "pages": len(documents),
            "chunks": len(chunks),
            "first_chunk": chunks[0].page_content,
            "metadata": chunks[0].metadata
    }


@app.post("/chat")
async def chat_with_pdf(req: chatRequest):
        embeddings = HuggingFaceEmbeddings(
         model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vector_store = Chroma(
            persist_directory="db",
            embedding_function=embeddings
        )

        retriever = vector_store.as_retriever(search_kwargs={"k": 2})
        docs = retriever.invoke(req.question)

        context = "\n\n".join(doc.page_content for doc in docs)

        messages = prompt.invoke({
            "context": context,
            "question": req.question
        })


        response = model.invoke(messages)
        
        return {
            "question": req.question,
            "answer": response.content
        }
    