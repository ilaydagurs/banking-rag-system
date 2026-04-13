"""
Text preprocessing module for cleaning and normalizing document content.
Handles banking-specific text cleaning and normalization.
"""

import re
from typing import List, Optional
import unicodedata

from src.utils.logger import LoggerMixin


class TextPreprocessor(LoggerMixin):
    """
    Preprocesses text content for better retrieval and generation quality.
    Includes banking-specific cleaning rules.
    """
    
    def __init__(
        self,
        remove_urls: bool = True,
        remove_emails: bool = False,
        remove_phone_numbers: bool = False,
        normalize_whitespace: bool = True,
        remove_special_chars: bool = False,
        lowercase: bool = False,
        min_length: int = 10
    ) -> None:
        """
        Initialize text preprocessor.
        
        Args:
            remove_urls: Remove URLs from text
            remove_emails: Remove email addresses
            remove_phone_numbers: Remove phone numbers
            normalize_whitespace: Normalize whitespace
            remove_special_chars: Remove special characters
            lowercase: Convert to lowercase
            min_length: Minimum text length to keep
        """
        super().__init__()
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_phone_numbers = remove_phone_numbers
        self.normalize_whitespace = normalize_whitespace
        self.remove_special_chars = remove_special_chars
        self.lowercase = lowercase
        self.min_length = min_length
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
    
    def _compile_patterns(self) -> None:
        """Compile regex patterns for text cleaning."""
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        self.phone_pattern = re.compile(
            r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        )
        self.whitespace_pattern = re.compile(r'\s+')
        self.special_chars_pattern = re.compile(r'[^\w\s.,!?;:()\-€$%]')
        
        # Banking-specific patterns
        self.account_number_pattern = re.compile(r'\b\d{10,20}\b')
        self.iban_pattern = re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b')
    
    def preprocess(self, text: str) -> str:
        """
        Apply all preprocessing steps to text.
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text
        """
        if not text or not text.strip():
            return ""
        
        self.log_operation(
            "preprocess",
            status="started",
            input_length=len(text)
        )
        
        # Apply preprocessing steps in order
        text = self._normalize_unicode(text)
        text = self._remove_control_characters(text)
        
        if self.remove_urls:
            text = self._remove_urls(text)
        
        if self.remove_emails:
            text = self._remove_emails(text)
        
        if self.remove_phone_numbers:
            text = self._remove_phone_numbers(text)
        
        # Banking-specific: Mask sensitive information
        text = self._mask_sensitive_info(text)
        
        if self.remove_special_chars:
            text = self._remove_special_chars(text)
        
        if self.normalize_whitespace:
            text = self._normalize_whitespace(text)
        
        if self.lowercase:
            text = text.lower()
        
        # Remove very short texts
        if len(text.strip()) < self.min_length:
            self.logger.debug(f"Text too short after preprocessing: {len(text)} chars")
            return ""
        
        self.log_operation(
            "preprocess",
            status="completed",
            output_length=len(text)
        )
        
        return text.strip()
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]
    
    def _normalize_unicode(self, text: str) -> str:
        """
        Normalize unicode characters.
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Normalize to NFC form (canonical composition)
        return unicodedata.normalize('NFC', text)
    
    def _remove_control_characters(self, text: str) -> str:
        """
        Remove control characters except newlines and tabs.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        return ''.join(
            char for char in text
            if unicodedata.category(char)[0] != 'C' or char in '\n\t\r'
        )
    
    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return self.url_pattern.sub('', text)
    
    def _remove_emails(self, text: str) -> str:
        """Remove email addresses from text."""
        return self.email_pattern.sub('[EMAIL]', text)
    
    def _remove_phone_numbers(self, text: str) -> str:
        """Remove phone numbers from text."""
        return self.phone_pattern.sub('[PHONE]', text)
    
    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters while keeping punctuation."""
        return self.special_chars_pattern.sub('', text)
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace (multiple spaces, tabs, newlines).
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        # Replace multiple whitespace with single space
        text = self.whitespace_pattern.sub(' ', text)
        
        # Clean up around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])\s+', r'\1 ', text)
        
        return text
    
    def _mask_sensitive_info(self, text: str) -> str:
        """
        Mask sensitive banking information.
        This is important for privacy and security.
        
        Args:
            text: Input text
            
        Returns:
            Text with masked sensitive information
        """
        # Mask account numbers (keep first 4 and last 4 digits)
        def mask_account(match: re.Match) -> str:
            number = match.group(0)
            if len(number) > 8:
                return number[:4] + '*' * (len(number) - 8) + number[-4:]
            return number
        
        text = self.account_number_pattern.sub(mask_account, text)
        
        # Mask IBAN (keep country code and last 4 digits)
        def mask_iban(match: re.Match) -> str:
            iban = match.group(0)
            if len(iban) > 8:
                return iban[:4] + '*' * (len(iban) - 8) + iban[-4:]
            return iban
        
        text = self.iban_pattern.sub(mask_iban, text)
        
        return text
    
    def clean_for_embedding(self, text: str) -> str:
        """
        Special preprocessing for embedding generation.
        More aggressive cleaning for better semantic representation.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text optimized for embeddings
        """
        # Apply standard preprocessing
        text = self.preprocess(text)
        
        # Additional cleaning for embeddings
        # Remove excessive punctuation
        text = re.sub(r'([.,!?;:]){2,}', r'\1', text)
        
        # Remove standalone numbers (but keep numbers in context)
        text = re.sub(r'\b\d+\b(?!\s*[A-Za-zğüşıöçĞÜŞİÖÇ])', '', text)
        
        # Normalize currency symbols
        text = re.sub(r'[€$£¥₺]', 'TL', text)
        
        return text.strip()


class BankingTextNormalizer(LoggerMixin):
    """
    Banking-specific text normalization.
    Handles domain-specific terminology and abbreviations.
    """
    
    # Banking term mappings (Turkish)
    TERM_MAPPINGS = {
        'kredi kartı': 'kredi_karti',
        'banka kartı': 'banka_karti',
        'hesap numarası': 'hesap_numarasi',
        'müşteri temsilcisi': 'musteri_temsilcisi',
        'internet bankacılığı': 'internet_bankaciligi',
        'mobil bankacılık': 'mobil_bankacilik',
        'atm': 'ATM',
        'pos': 'POS',
        'eft': 'EFT',
        'havale': 'havale',
    }
    
    def normalize_banking_terms(self, text: str) -> str:
        """
        Normalize banking-specific terms for better matching.
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized banking terms
        """
        normalized = text
        
        for term, replacement in self.TERM_MAPPINGS.items():
            # Case-insensitive replacement
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            normalized = pattern.sub(replacement, normalized)
        
        return normalized

# Made with Bob
