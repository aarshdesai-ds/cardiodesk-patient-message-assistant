from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from src.utils.config import config

load_dotenv()

model = ChatOpenAI(model = config["llm"]["model"], temperature=config["llm"]["temperature"])
