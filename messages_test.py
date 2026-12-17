"""
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()
model = init_chat_model("groq:openai/gpt-oss-20b")

messages = [
    SystemMessage("You are a friendly Python teacher. Answer in one short line."),
    HumanMessage("What is a list?"),
]

response = model.invoke(messages)
print(type(response))
print(response.text)
"""