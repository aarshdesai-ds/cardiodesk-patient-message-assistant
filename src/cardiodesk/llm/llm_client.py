from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from cardiodesk.utils.config import config

load_dotenv()

model = ChatOpenAI(model = config["llm"]["model"], temperature=config["llm"]["temperature"])
