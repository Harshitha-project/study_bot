import os
import re
import datetime
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ✅ Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing in .env file")

if not mongo_uri:
    raise ValueError("MONGODB_URI is missing in .env file")

# ✅ FastAPI app
app = FastAPI(title="Study Bot API")

# ✅ CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# ✅ MongoDB Connection (Atlas)
client = MongoClient(mongo_uri)
db = client["StudyBotDB"]
collection = db["chat_history"]

# ✅ Request Model
class ChatRequest(BaseModel):
    user_id: str
    question: str


# ✅ Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are Study Bot, an AI assistant that helps students with academic questions. "
            "Explain answers clearly, simply, and in structured format when possible."
        ),
        ("placeholder", "{history}"),
        ("user", "{question}")
    ]
)

# ✅ LLM Setup
llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.1-8b-instant"
)


chain = prompt | llm


# ✅ Extract name if user says "My name is ___"
def extract_name(text):
    match = re.search(r"my name is (\w+)", text.lower())
    if match:
        return match.group(1)
    return None


# ✅ Get chat history from MongoDB (IMPORTANT FIX)
def get_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)

    history = []

    for chat in chats:
        if chat["role"] == "user":
            history.append(HumanMessage(content=chat["message"]))
        elif chat["role"] == "assistant":
            history.append(AIMessage(content=chat["message"]))
        elif chat["role"] == "system":
            history.append(SystemMessage(content=chat["message"]))

    return history


# ✅ Home Route
@app.get("/")
def home():
    return {"message": "Welcome to the Study Bot API 🚀"}


# ✅ Chat Route
@app.post("/chat")
def chat(request: ChatRequest):
    try:
        # Get previous chat history
        history = get_history(request.user_id)

        # Extract name feature
        name = extract_name(request.question)
        if name:
            collection.insert_one({
                "user_id": request.user_id,
                "role": "system",
                "message": f"The user's name is {name}",
                "timestamp": datetime.datetime.utcnow()
            })

        # Get response from LLM
        response = chain.invoke({
            "history": history,
            "question": request.question
        })

        # Save user message
        collection.insert_one({
            "user_id": request.user_id,
            "role": "user",
            "message": request.question,
            "timestamp": datetime.datetime.utcnow()
        })

        # Save assistant message
        collection.insert_one({
            "user_id": request.user_id,
            "role": "assistant",
            "message": response.content,
            "timestamp": datetime.datetime.utcnow()
        })

        return {"response": response.content}

    except Exception as e:
        return {"error": str(e)}
