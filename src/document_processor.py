
import pymupdf
from pathlib import Path


def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_text = ""

    for page_number, page in enumerate(document):

        text = page.get_text()

        extracted_text += text + "\n"

    document.close()

    return extracted_text


# Testing PDF extraction

project_folder = Path(__file__).resolve().parent.parent

pdf_path = project_folder / "data" / "document" / "speech 1.pdf"

text = extract_text_from_pdf(pdf_path)

print("Extracted PDF Text:")
print(text)
