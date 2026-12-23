import os
import csv
import re
import unicodedata
import pymupdf
import pytesseract
from pptx import Presentation
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DATASET_FOLDER = "dataset"
OUTPUT_FILE = "extracted_documents.csv"
# Text cleaning
def clean_text(text):
    cleaned_text = ""

    for character in text:
        if unicodedata.category(character) == "Cc":
            if character in "\n\t\r":
                cleaned_text += character
        else:
            cleaned_text += character

    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

    return cleaned_text.strip()

# PDF extraction
def extract_pdf(file_path):
    text = ""

    document = pymupdf.open(file_path)

    for page_number, page in enumerate(document, start=1):

        extracted_text = page.get_text().strip()

        # Use OCR if the page has little or no extractable text
        if len(extracted_text) < 50:
            print(f"Using OCR on page {page_number}: {os.path.basename(file_path)}")

            pix = page.get_pixmap(dpi=200)
            image = pix.pil_image()

            extracted_text = pytesseract.image_to_string(
                image,
                lang="eng"
            )

        text += extracted_text + "\n"

    document.close()

    return text


# PowerPoint extraction
def extract_powerpoint(file_path):
    text = ""

    presentation = Presentation(file_path)

    for slide_number, slide in enumerate(presentation.slides, start=1):
        text += f"\nSlide {slide_number}\n"

        for shape in slide.shapes:
            if shape.has_text_frame:
                text += shape.text + "\n"

    return text


# Process all documents
def process_documents():
    documents = []

    for category in os.listdir(DATASET_FOLDER):
        category_path = os.path.join(DATASET_FOLDER, category)

        if not os.path.isdir(category_path):
            continue

        for filename in os.listdir(category_path):
            file_path = os.path.join(category_path, filename)

            extension = os.path.splitext(filename)[1].lower()

            try:
                if extension == ".pdf":
                    extracted_text = extract_pdf(file_path)

                elif extension == ".pptx":
                    extracted_text = extract_powerpoint(file_path)

                else:
                    continue
                extracted_text = clean_text(extracted_text)
                documents.append({
    "filename": filename,
    "category": category,
    "format": extension,
    "course": "",
    "topic": "",
    "text": extracted_text
})
                print(f"Processed: {filename}")

            except Exception as error:
                print(f"Could not process {filename}: {error}")

    return documents


# Save results to CSV
def save_to_csv(documents):

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:

        fieldnames = ["filename", "category", "format", "course", "topic", "text"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(documents)

    print(f"\nSaved {len(documents)} documents to {OUTPUT_FILE}")


# Main execution
if __name__ == "__main__":

    print("Starting document extraction...\n")

    extracted_documents = process_documents()

    save_to_csv(extracted_documents)

    print("\nDocument extraction completed!")
