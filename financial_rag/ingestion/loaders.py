"""Document loaders for PDF / DOCX / TXT / HTML, plus FinQA metadata parsing.

The FinQA fragments produced by ``scripts/prepare_finqa.py`` are ``.txt`` files
with a small header (``Source``, ``FinQA ID``, ``Document role``, ``Topics``)
that we parse into structured metadata used later for filtering.
"""

import re
from pathlib import Path
from typing import Dict, List

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from financial_rag.schemas import Document


def load_pdf(path: str) -> List[Document]:
    reader = PdfReader(path)
    documents: List[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "source": Path(path).name,
                        "page": page_number,
                        "file_type": "pdf",
                    },
                )
            )

    return documents


def load_docx(path: str) -> List[Document]:
    doc = DocxDocument(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    return [
        Document(
            text=text,
            metadata={"source": Path(path).name, "page": None, "file_type": "docx"},
        )
    ]


def parse_finqa_metadata(text: str, fallback_source: str) -> Dict:
    """Parse the header block of a prepared FinQA fragment into metadata."""
    metadata: Dict = {
        "source": fallback_source,
        "page": None,
        "file_type": "txt",
    }

    source_match = re.search(r"^Source:\s*(.+)$", text, re.MULTILINE)
    if source_match:
        source = source_match.group(1).strip()
        metadata["source"] = source

        parts = source.split("/")
        if len(parts) >= 2:
            metadata["company"] = parts[0].upper()
            metadata["year"] = parts[1]

        page_match = re.search(r"page_(\d+)", source)
        if page_match:
            metadata["page"] = int(page_match.group(1))

    finqa_match = re.search(r"^FinQA ID:\s*(.+)$", text, re.MULTILINE)
    if finqa_match:
        metadata["finqa_id"] = finqa_match.group(1).strip()

    role_match = re.search(r"^Document role:\s*(.+)$", text, re.MULTILINE)
    if role_match:
        metadata["role"] = role_match.group(1).strip()

    topics_match = re.search(r"^Topics:\s*(.+)$", text, re.MULTILINE)
    if topics_match:
        topics = [
            topic.strip()
            for topic in topics_match.group(1).split(",")
            if topic.strip() and topic.strip() != "distractor"
        ]
        metadata["topics"] = topics

    return metadata


def load_txt(path: str) -> List[Document]:
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()

    metadata = parse_finqa_metadata(text, Path(path).name)
    return [Document(text=text, metadata=metadata)]


def load_html(path: str) -> List[Document]:
    with open(path, "r", encoding="utf-8") as file:
        soup = BeautifulSoup(file.read(), "html.parser")

    text = soup.get_text(separator="\n")
    return [
        Document(
            text=text,
            metadata={"source": Path(path).name, "page": None, "file_type": "html"},
        )
    ]


def load_document(path: str) -> List[Document]:
    suffix = Path(path).suffix.lower()

    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix == ".txt":
        return load_txt(path)
    if suffix in {".html", ".htm"}:
        return load_html(path)

    raise ValueError(f"Unsupported file format: {suffix}")


def load_documents_from_folder(folder_path: str) -> List[Document]:
    all_documents: List[Document] = []

    for path in sorted(Path(folder_path).iterdir()):
        if path.is_file():
            try:
                all_documents.extend(load_document(str(path)))
            except Exception as error:  # noqa: BLE001 - report and continue
                print(f"Failed to load {path}: {error}")

    return all_documents
