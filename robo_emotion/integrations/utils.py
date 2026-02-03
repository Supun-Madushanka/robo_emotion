"""Utility functions for integrations."""

import re


def clean_reply(text: str) -> str:
    """Clean text by removing emojis and extra whitespace.
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    # Remove emojis
    text = re.sub(r"[\U00010000-\U0010FFFF]", "", text)
    text = text.replace("😊", "").replace("🙂", "").replace("😀", "").replace("😂", "")
    # Clean whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
