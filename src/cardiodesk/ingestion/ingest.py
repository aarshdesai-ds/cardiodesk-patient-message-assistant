from dotenv import load_dotenv

load_dotenv()

from cardiodesk.chunking.chunker import add_chunk_header, split_by_headings, split_long_sections
from cardiodesk.ingestion.loader import load_clinic_docs, load_education_pages
from cardiodesk.vectordb.vector_store import build_store, make_ids

if __name__ == "__main__":
    # Education pages
    pages = load_education_pages()
    sections = []
    for page in pages:
        sections.extend(split_by_headings(page))
    education = split_long_sections(sections)

    # Clinic policies
    clinic = load_clinic_docs()

    # Combine, add headers, ids, store
    chunks = add_chunk_header(education + clinic)
    ids = make_ids(chunks)
    print("IDs unique:", len(set(ids)) == len(ids))
    store = build_store(chunks, ids)

    # Summary
    print("Pages loaded:     ", len(pages))
    print("Sections:         ", len(sections))
    print("Education chunks: ", len(education))
    print("Clinic chunks:    ", len(clinic))
    print("Total in store:   ", len(store.get()["ids"]))

    # Is the blood pressure table in one piece?
    whole = [
        c
        for c in education
        if "Hypertensive Crisis" in c.page_content and "Higher than 120" in c.page_content
    ]
    print("\nBlood pressure table in one chunk:", len(whole) == 1)
    if whole:
        print(whole[0].metadata["chunk_id"], "|", len(whole[0].page_content), "characters")

    print("\n--- Clinic chunks ---")
    for chunk in clinic:
        print(
            f"  {chunk.metadata['chunk_id']} | {chunk.metadata['topic']} | {chunk.metadata['section']}"
        )

    print("\n--- Sample education chunk ---")
    print(education[20].metadata)
    print(education[20].page_content[:250])

    print("\n--- Sample clinic chunk ---")
    print(clinic[0].metadata)
    print(clinic[0].page_content[:250])

    # Test searches
    searches = [
        ("symptoms of a heart attack", None),
        ("feeling very tired with AFib", {"doc_type": "education"}),
        ("refill before travelling", {"doc_type": "clinic_policy"}),
    ]
    for query, filt in searches:
        print(f"\n--- Search: {query} | filter: {filt} ---")
        for doc in store.similarity_search(query, k=3, filter=filt):
            print(
                f"  {doc.metadata['doc_type']} | {doc.metadata['topic']} | {doc.metadata['section']}"
            )
