import os  
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langchain_core.tools import Tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver


load_dotenv()


model_name = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
temperature = os.getenv("TEMPERATURE", "0")
api_key = os.getenv("VOCAREUM_API_KEY")


if not api_key:
    raise ValueError("VOCAREUM_API_KEY environment variable is not set")

model = ChatOpenAI(
    model=model_name,
    temperature=float(temperature),  
    base_url="https://openai.vocareum.com/v1",
    api_key=api_key,
)

orchestrator = create_react_agent(
    model=model,
    tools=[
        Tool(
            name="get_length",
            func=lambda x: len(x),
            description="Returns the length of a string.",
        ),
    ],
    prompt=SystemMessage(
        content="You're an engaging and helpful assistant for CultPass.",
    ),
    checkpointer=MemorySaver(),
)