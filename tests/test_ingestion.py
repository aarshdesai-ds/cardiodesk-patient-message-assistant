"""Offline tests for the clinic policy documents. MedlinePlus pages are not downloaded."""

from cardiodesk.chunking.chunker import add_chunk_header
from cardiodesk.ingestion.loader import load_clinic_docs
from cardiodesk.vectordb.vector_store import make_ids


def test_clinic_docs_load_with_metadata():
    docs = load_clinic_docs()
    assert len(docs) == 15
    assert {doc.metadata["source"] for doc in docs} == {
        "appointments",
        "portal-messages",
        "prescriptions",
        "urgent-symptoms",
    }
    assert {doc.metadata["doc_type"] for doc in docs} == {"clinic_policy"}


def test_clinic_chunk_ids_are_unique():
    ids = make_ids(add_chunk_header(load_clinic_docs()))
    assert len(ids) == len(set(ids)) == 15
