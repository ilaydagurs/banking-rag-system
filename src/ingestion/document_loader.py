"""
Document loader for various file formats.
Supports PDF, DOCX, TXT, and other common document formats.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

from pypdf import PdfReader
from docx import Document as DocxDocument

from src.utils.logger import LoggerMixin


@dataclass
class Document:
    """
    Represents a loaded document with metadata.
    """
    content: str
    metadata: Dict[str, Any]
    
    def __post_init__(self) -> None:
        """Validate document after initialization."""
        if not self.content or not self.content.strip():
            raise ValueError("Document content cannot be empty")


class DocumentLoader(LoggerMixin):
    """
    Loads documents from various file formats.
    Extracts text content and metadata for downstream processing.
    """
    
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
    
    def __init__(self) -> None:
        """Initialize document loader."""
        super().__init__()
    
    def load_document(self, file_path: str) -> Document:
        """
        Load a single document from file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document object with content and metadata
            
        Raises:
            ValueError: If file format is not supported
            FileNotFoundError: If file doesn't exist
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {path.suffix}. "
                f"Supported formats: {self.SUPPORTED_EXTENSIONS}"
            )
        
        self.log_operation("load_document", status="started", file_path=str(path))
        
        try:
            # Load based on file extension
            if path.suffix.lower() == ".pdf":
                content = self._load_pdf(path)
            elif path.suffix.lower() == ".docx":
                content = self._load_docx(path)
            elif path.suffix.lower() in {".txt", ".md"}:
                content = self._load_text(path)
            else:
                raise ValueError(f"Unsupported format: {path.suffix}")
            
            # Create metadata
            metadata = self._create_metadata(path, content)
            
            document = Document(content=content, metadata=metadata)
            
            self.log_operation(
                "load_document",
                status="completed",
                file_path=str(path),
                content_length=len(content),
                char_count=len(content)
            )
            
            return document
            
        except Exception as e:
            self.log_error(e, "load_document", file_path=str(path))
            raise
    
    def load_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        file_pattern: Optional[str] = None
    ) -> List[Document]:
        """
        Load all documents from a directory.
        
        Args:
            directory_path: Path to directory
            recursive: Whether to search subdirectories
            file_pattern: Optional regex pattern to filter files
            
        Returns:
            List of Document objects
        """
        path = Path(directory_path)
        
        if not path.exists() or not path.is_dir():
            raise ValueError(f"Invalid directory: {directory_path}")
        
        self.log_operation(
            "load_directory",
            status="started",
            directory=str(path),
            recursive=recursive
        )
        
        documents = []
        pattern = re.compile(file_pattern) if file_pattern else None
        
        # Get all files
        if recursive:
            files = [f for f in path.rglob("*") if f.is_file()]
        else:
            files = [f for f in path.glob("*") if f.is_file()]
        
        # Filter by extension and pattern
        files = [
            f for f in files
            if f.suffix.lower() in self.SUPPORTED_EXTENSIONS
            and (pattern is None or pattern.search(f.name))
        ]
        
        # Load each file
        for file_path in files:
            try:
                doc = self.load_document(str(file_path))
                documents.append(doc)
            except Exception as e:
                self.logger.warning(
                    f"Failed to load file: {file_path}",
                    error=str(e)
                )
                continue
        
        self.log_operation(
            "load_directory",
            status="completed",
            directory=str(path),
            files_loaded=len(documents),
            files_total=len(files)
        )
        
        return documents
    
    def _load_pdf(self, path: Path) -> str:
        """
        Load text content from PDF file.
        
        Args:
            path: Path to PDF file
            
        Returns:
            Extracted text content
        """
        try:
            reader = PdfReader(str(path))
            text_parts = []
            
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text.strip():
                    text_parts.append(text)
            
            content = "\n\n".join(text_parts)
            
            if not content.strip():
                self.logger.warning(f"No text extracted from PDF: {path}")
            
            return content
            
        except Exception as e:
            raise ValueError(f"Failed to load PDF {path}: {str(e)}")
    
    def _load_docx(self, path: Path) -> str:
        """
        Load text content from DOCX file.
        
        Args:
            path: Path to DOCX file
            
        Returns:
            Extracted text content
        """
        try:
            doc = DocxDocument(str(path))
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            content = "\n\n".join(paragraphs)
            
            if not content.strip():
                self.logger.warning(f"No text extracted from DOCX: {path}")
            
            return content
            
        except Exception as e:
            raise ValueError(f"Failed to load DOCX {path}: {str(e)}")
    
    def _load_text(self, path: Path) -> str:
        """
        Load text content from plain text file.
        
        Args:
            path: Path to text file
            
        Returns:
            File content
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            
            if not content.strip():
                self.logger.warning(f"Empty text file: {path}")
            
            return content
            
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(path, "r", encoding="latin-1") as f:
                    content = f.read()
                return content
            except Exception as e:
                raise ValueError(f"Failed to load text file {path}: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to load text file {path}: {str(e)}")
    
    def _create_metadata(self, path: Path, content: str) -> Dict[str, Any]:
        """
        Create metadata for a document.
        
        Args:
            path: File path
            content: Document content
            
        Returns:
            Metadata dictionary
        """
        stat = path.stat()
        
        return {
            "source": str(path),
            "filename": path.name,
            "file_type": path.suffix.lower(),
            "file_size": stat.st_size,
            "created_at": stat.st_ctime,
            "modified_at": stat.st_mtime,
            "char_count": len(content),
            "word_count": len(content.split()),
            "line_count": len(content.splitlines()),
        }

# Made with Bob
