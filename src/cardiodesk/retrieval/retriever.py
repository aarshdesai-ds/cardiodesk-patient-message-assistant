from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from cardiodesk.utils.config import config

load_dotenv()

store = Chroma(
    collection_name=config["vectordb"]["collection_name"],
    embedding_function=OpenAIEmbeddings(model=config["embeddings"]["model"]),
    persist_directory=config["vectordb"]["persist_directory"],
)


def docs_to_context(docs):
    contents = [doc.page_content for doc in docs]
    return "\n\n".join(contents)


def docs_to_sources(docs):
    sources = []
    for doc in docs:
        entry = {
            "source_title": doc.metadata["source_title"],
            "section": doc.metadata["section"],
            "url": doc.metadata["url"],
        }
        if entry not in sources:
            sources.append(entry)
    return sources
