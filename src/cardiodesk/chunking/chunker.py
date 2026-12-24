from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document 
import os
from cardiodesk.ingestion.loader import SOURCES, clean_text
from cardiodesk.utils.config import config

def split_by_headings(doc):
    topic = SOURCES[doc.metadata['source']]
    lines_so_far = []
    sections = []
    heading = "Overview"
    for line in clean_text(doc.page_content).strip().splitlines():
        if line.endswith("?") and len(line) < 90:
            if lines_so_far:
                sections.append(Document(page_content = "\n".join(lines_so_far), metadata = {"doc_type":"education",
                                                                                             "source": os.path.basename(doc.metadata['source'].removesuffix('.html')),
                                                                                             "topic":topic,
                                                                                             "section":heading,
                                                                                             "source_title": "MedlinePlus: " + topic,
                                                                                             "url":doc.metadata['source']}))
            heading = line
            lines_so_far = []

        else:
            lines_so_far.append(line)
    if lines_so_far:
        sections.append(Document(page_content = "\n".join(lines_so_far), metadata = {"doc_type":"education",
                                                                                     "source": os.path.basename(doc.metadata['source'].removesuffix('.html')),
                                                                                             "topic":topic,
                                                                                             "section":heading,
                                                                                             "source_title": "MedlinePlus: " + topic,
                                                                                             "url":doc.metadata['source']}))
    return sections

def split_long_sections(sections):
    splitter = RecursiveCharacterTextSplitter(chunk_size=config["chunking"]["chunk_size"], chunk_overlap=config["chunking"]["chunk_overlap"])
    return splitter.split_documents(sections)

def add_section(chunks):
    for chunk in chunks:
        headings = []
        title = ""
        for line in chunk.page_content.splitlines():
            
            if line.startswith("## "):
                section = line.removeprefix("## ")
                headings.append(section)
            if line.startswith("# "):
                title = line.removeprefix("# ")

        if headings:
            section = " / ".join(headings)
        elif title:
            section = title
        else:
            section = chunk.metadata['source']

        chunk.metadata['section'] = section
    return chunks

def add_chunk_header(chunks):
    for chunk in chunks:
        header = f"Source: {chunk.metadata['source_title']} | Section: {chunk.metadata['section']}"
        chunk.page_content = header + "\n" + chunk.page_content

    return chunks
