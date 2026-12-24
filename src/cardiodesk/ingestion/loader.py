from dotenv import load_dotenv

load_dotenv()

import os

import bs4
from langchain_community.document_loaders import DirectoryLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter

from cardiodesk.utils.config import config

# Target MedlinePlus high blood pressure URL


SOURCES = {
    "https://medlineplus.gov/highbloodpressure.html": "High blood pressure",
    "https://medlineplus.gov/heartfailure.html": "Heart failure",
    "https://medlineplus.gov/atrialfibrillation.html": "Atrial fibrillation",
    "https://medlineplus.gov/heartattack.html": "Heart attack",
    "https://medlineplus.gov/cholesterol.html": "Cholesterol",
    "https://medlineplus.gov/angina.html": "Angina",
    "https://medlineplus.gov/heartvalvediseases.html": "Heart valve diseases",
    "https://medlineplus.gov/bloodthinners.html": "Blood thinners",
}


def load_education_pages():
    # Filter to only grab the core health topic content
    loader = WebBaseLoader(
        web_paths=list(SOURCES.keys()),
        bs_kwargs={"parse_only": bs4.SoupStrainer(id="topic-summary")},
        bs_get_text_kwargs={"separator": "\n", "strip": True},
    )
    docs = loader.load()
    return docs


def clean_text(text):
    cleaned = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        first = line[0]
        if cleaned and first in ",.;:)":
            cleaned[-1] = cleaned[-1] + line
        elif cleaned and first.islower():
            if cleaned[-1].endswith("("):
                cleaned[-1] = cleaned[-1] + line
            else:
                cleaned[-1] = cleaned[-1] + " " + line
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def load_clinic_docs():
    loader = DirectoryLoader(
        path=config["data"]["clinic_folder"],
        glob="*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()

    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "topic"), ("##", "section")])

    chunks = []
    for doc in docs:
        source = os.path.basename(doc.metadata["source"]).removesuffix(".md")
        for chunk in splitter.split_text(doc.page_content):
            chunk.metadata["doc_type"] = "clinic_policy"
            chunk.metadata["source"] = source
            chunk.metadata["source_title"] = "Riverbend Heart Clinic: " + chunk.metadata["topic"]
            chunk.metadata["url"] = ""
            chunks.append(chunk)
    return chunks
