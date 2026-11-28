
from pathlib import Path
from pypdf import PdfReader


def load_pdf_documents(folder_path="documents"):
    """
    Extract text from every page of all PDF files.
    Preserve source filename and page number.
    Skip pages that contain no extractable text.
    """

    documents = []
    pdf_folder = Path(folder_path)

    if not pdf_folder.exists():
        raise FileNotFoundError(
            f"PDF folder not found: {pdf_folder}"
        )

    pdf_files = sorted(pdf_folder.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in the documents folder."
        )

    for pdf_file in pdf_files:
        print(f"\nReading: {pdf_file.name}")

        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            documents.append({
                "text": text,
                "metadata": {
                    "source": pdf_file.name,
                    "page": page_number
                }
            })

        print(f"Total pages: {len(reader.pages)}")

    return documents


if __name__ == "__main__":
    pages = load_pdf_documents()

    print("\nPDF EXTRACTION SUMMARY")
    print("----------------------")
    print(f"Extracted pages: {len(pages)}")

    if pages:
        print("\nFirst extracted page:")
        print("Source:", pages[0]["metadata"]["source"])
        print("Page:", pages[0]["metadata"]["page"])
        print("Text preview:")
        print(pages[0]["text"][:300])
