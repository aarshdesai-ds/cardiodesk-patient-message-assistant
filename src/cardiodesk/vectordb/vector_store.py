from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from cardiodesk.utils.config import config


def make_ids(chunks):
    counters = {}
    ids = []
    for chunk in chunks:
        source = chunk.metadata["source"]
        number = counters.get(source, 0)
        chunk_id = f"{source}-{number}"
        chunk.metadata["chunk_id"] = chunk_id
        ids.append(chunk_id)
        counters[source] = number + 1
    return ids


def build_store(chunks, ids):
    store = Chroma(
        collection_name=config["vectordb"]["collection_name"],
        embedding_function=OpenAIEmbeddings(model=config["embeddings"]["model"]),
        persist_directory=config["vectordb"]["persist_directory"],
    )
    store.add_documents(chunks, ids=ids)
    return store
