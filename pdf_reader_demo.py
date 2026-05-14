"""
Quick experiment: Reading a PDF using pypdf.
This is a standalone demo — not part of the RAG pipeline.
"""

from pypdf import PdfReader

pdf_path = "test.pdf"

try:
    reader = PdfReader(pdf_path)
except FileNotFoundError:
    print(f"Error: '{pdf_path}' not found.")
    exit(1)

print(f"Total pages: {len(reader.pages)}\n")

text = ""
for i, page in enumerate(reader.pages):
    page_text = page.extract_text()
    if page_text:
        text += page_text
    else:
        print(f"No text found on page {i + 1}")

print(text)
