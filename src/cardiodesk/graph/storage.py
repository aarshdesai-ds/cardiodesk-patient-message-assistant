import sqlite3

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from cardiodesk.utils.config import config

DB_PATH = config["storage"]["db_path"]

serde = JsonPlusSerializer(
    allowed_msgpack_modules=[("cardiodesk.prompts.schemas", "MessageAnalysis")]
)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)

checkpointer = SqliteSaver(conn=conn, serde=serde)


def config_for(case_id):
    return {"configurable": {"thread_id": f"case-{case_id}"}}
