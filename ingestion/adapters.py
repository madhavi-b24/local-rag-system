from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Protocol

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)


class IngestionAdapter(Protocol):
    """Adapter interface for converting source files into LangChain documents."""

    def load(
        self,
        file,
        source_name: str,
        origin: str,
    ) -> list[Document]:
        ...


def _reset_file_pointer(file) -> None:
    if hasattr(file, "seek"):
        try:
            file.seek(0)
        except Exception:
            logger.debug(
                "Could not reset file pointer before ingestion fallback.",
                exc_info=True,
            )


class PypdfPdfAdapter:
    """Backward-compatible PDF adapter using the original pypdf behavior."""

    def load(
        self,
        file,
        source_name: str,
        origin: str,
    ) -> list[Document]:
        _reset_file_pointer(file)

        reader = PdfReader(file)
        documents = []

        for page_number, page in enumerate(
            reader.pages,
            start=1,
        ):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_name,
                        "page": page_number,
                        "origin": origin,
                    },
                )
            )

        return documents


class DoclingPdfAdapter:
    """PDF adapter that preserves document structure through Docling markdown."""

    def __init__(self) -> None:
        try:
            from docling.document_converter import DocumentConverter
        except Exception as exc:
            raise ImportError(
                "Docling is not installed or could not be imported."
            ) from exc

        self._converter = DocumentConverter()

    def load(
        self,
        file,
        source_name: str,
        origin: str,
    ) -> list[Document]:
        source_path, temp_path = self._as_path(
            file,
            source_name,
        )

        try:
            result = self._converter.convert(
                source_path
            )
            docling_document = result.document

            documents = self._page_documents(
                docling_document,
                source_name,
                origin,
            )

            if documents:
                return documents

            full_text = docling_document.export_to_markdown()

            if not full_text.strip():
                return []

            return [
                Document(
                    page_content=full_text,
                    metadata={
                        "source": source_name,
                        "origin": origin,
                        "parser": "docling",
                    },
                )
            ]
        finally:
            if temp_path is not None:
                temp_path.unlink(
                    missing_ok=True
                )

    def _as_path(
        self,
        file,
        source_name: str,
    ) -> tuple[Path, Path | None]:
        if isinstance(file, (str, Path)):
            return Path(file), None

        suffix = Path(source_name).suffix or ".pdf"

        with NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            _reset_file_pointer(file)
            temp_file.write(
                self._read_binary(file)
            )
            return Path(temp_file.name), Path(temp_file.name)

    def _read_binary(
        self,
        file: BinaryIO,
    ) -> bytes:
        content = file.read()

        if isinstance(content, str):
            return content.encode(
                "utf-8",
                errors="ignore",
            )

        return content

    def _page_documents(
        self,
        docling_document,
        source_name: str,
        origin: str,
    ) -> list[Document]:
        page_count = self._page_count(
            docling_document
        )
        documents = []

        for page_number in range(
            1,
            page_count + 1,
        ):
            text = docling_document.export_to_markdown(
                page_no=page_number
            )

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_name,
                        "page": page_number,
                        "origin": origin,
                        "parser": "docling",
                    },
                )
            )

        return documents

    def _page_count(
        self,
        docling_document,
    ) -> int:
        page_count = getattr(
            docling_document,
            "num_pages",
            0,
        )

        if callable(page_count):
            page_count = page_count()

        try:
            return max(
                int(page_count),
                0,
            )
        except (TypeError, ValueError):
            return 0


class FallbackPdfAdapter:
    """Try Docling first, then fall back to the original pypdf loader."""

    def __init__(self) -> None:
        self._fallback_adapter = PypdfPdfAdapter()

        try:
            self._primary_adapter = DoclingPdfAdapter()
        except ImportError:
            self._primary_adapter = None

    def load(
        self,
        file,
        source_name: str,
        origin: str,
    ) -> list[Document]:
        if self._primary_adapter is not None:
            try:
                documents = self._primary_adapter.load(
                    file,
                    source_name,
                    origin,
                )

                if documents:
                    return documents
            except Exception:
                logger.warning(
                    "Docling PDF ingestion failed for %s; falling back to pypdf.",
                    source_name,
                    exc_info=True,
                )

        return self._fallback_adapter.load(
            file,
            source_name,
            origin,
        )


@lru_cache(maxsize=1)
def get_pdf_adapter() -> FallbackPdfAdapter:
    return FallbackPdfAdapter()
