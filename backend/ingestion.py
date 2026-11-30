
import pymupdf


def extract_text(pdf_path):

    pages = []

    with pymupdf.open(pdf_path) as doc:

        total_pages = len(doc)

        for page_number, page in enumerate(doc):

            text = page.get_text("text")

            pages.append({
                "text": text.strip(),
                "page": page_number + 1,
                "has_text": bool(text.strip())
            })

    return pages, total_pages


if __name__ == "__main__":

    pdf_path = "C:/Users/mital/Desktop/medi_rag/data/sample.pdf"

    pages, total_pages = extract_text(pdf_path)

    pages_with_text = [
        page for page in pages if page["has_text"]
    ]

    print(f"Total PDF pages: {total_pages}")
    print(f"Pages with extractable text: {len(pages_with_text)}")
    print(f"Pages without extractable text: {total_pages - len(pages_with_text)}")

    for page in pages:

        print(
        f"Page: {page['page']} | "
        f"Has Text: {page['has_text']} | "
        f"Characters: {len(page['text'])}"
    )