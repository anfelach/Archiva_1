"""
Shared text cleaning utilities for all retrieval tools.

This module provides functions to clean text retrieved from FAISS indexes
to ensure JSON serialization works correctly.
"""
import re
import unicodedata
from typing import Optional


def clean_for_json(text: Optional[str]) -> str:
    """
    Clean text to ensure it's safe for JSON serialization.
    
    Handles common issues from PDF extraction:
    - Control characters (form feeds, vertical tabs, etc.)
    - Ligatures (ﬁ, ﬂ, ﬀ)
    - Special Unicode characters (≥, ≤, –, —)
    - Non-ASCII characters that break JSON
    
    Args:
        text: Input text that may contain problematic characters
        
    Returns:
        Cleaned text safe for JSON serialization
        
    Example:
        >>> clean_for_json("Temperature ≥ 38°C with ﬁndings")
        'Temperature >= 38 C with findings'
    """
    if not text:
        return ""
    
    # Step 1: Normalize Unicode (NFKD = decomposed form)
    # This separates accents from letters
    try:
        text = unicodedata.normalize('NFKD', text)
        # Convert to ASCII, ignoring characters that can't be converted
        text = text.encode('ascii', 'ignore').decode('ascii')
    except Exception:
        # If normalization fails, continue with original text
        pass
    
    # Step 2: Remove control characters (0x00-0x1f, 0x7f-0x9f)
    # These include form feeds, vertical tabs, etc.
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', text)
    
    # Step 3: Replace common ligatures and special characters
    replacements = {
        # Ligatures (combined characters from PDFs)
        'ﬁ': 'fi',
        'ﬂ': 'fl',
        'ﬀ': 'ff',
        'ﬃ': 'ffi',
        'ﬄ': 'ffl',
        'ﬅ': 'ft',
        'ﬆ': 'st',
        # Comparison symbols
        '≥': '>=',
        '≤': '<=',
        '≠': '!=',
        '≈': '~',
        # Dashes and quotes
        '–': '-',  # en dash
        '—': '-',  # em dash
        '−': '-',  # minus sign
        ''': "'",  # left single quote
        ''': "'",  # right single quote
        '"': '"',  # left double quote
        '"': '"',  # right double quote
        '…': '...',  # ellipsis
        # Degree and other symbols
        '°': ' degrees ',
        '±': '+/-',
        '×': 'x',
        '÷': '/',
        # Bullets and markers
        '•': '-',
        '◦': '-',
        '▪': '-',
        '▫': '-',
    }
    
    for old_char, new_char in replacements.items():
        text = text.replace(old_char, new_char)
    
    # Step 4: Remove any remaining non-ASCII printable characters
    # Keep only: space (0x20) to tilde (0x7e), plus newline, tab, carriage return
    text = re.sub(r'[^\x20-\x7e\n\r\t]', ' ', text)
    
    # Step 5: Clean up whitespace
    # Replace multiple spaces/tabs with single space
    text = re.sub(r'[\t ]+', ' ', text)
    # Replace multiple newlines with double newline (preserve paragraphs)
    text = re.sub(r'\n\n+', '\n\n', text)
    # Remove trailing/leading whitespace
    text = text.strip()
    
    return text


def truncate_text(text: str, max_length: int = 900) -> str:
    """
    Truncate text to a maximum length, breaking at word boundaries.
    
    Args:
        text: Text to truncate
        max_length: Maximum length in characters
        
    Returns:
        Truncated text
    """
    if not text or len(text) <= max_length:
        return text
    
    # Try to break at a word boundary
    truncated = text[:max_length]
    last_space = truncated.rfind(' ')
    
    if last_space > max_length * 0.8:  # If space is in last 20%
        return truncated[:last_space] + '...'
    
    return truncated + '...'
