from PySide6.QtGui import QSyntaxHighlighter, QTextCharFormat, QColor
from spellchecker import SpellChecker
import logging
import os
import re
import threading

_SPELL_LOCK = threading.Lock()
_SHARED_SPELL_CHECKER = None
_WORD_RE = re.compile(r'\b[a-zA-Z]+\b')


def _get_shared_spell_checker() -> SpellChecker:
    """Return a lazily initialized read-only SpellChecker shared across views."""
    global _SHARED_SPELL_CHECKER
    if _SHARED_SPELL_CHECKER is None:
        with _SPELL_LOCK:
            if _SHARED_SPELL_CHECKER is None:
                spell = SpellChecker(language='en')
                dict_path = '/usr/share/dict/british-english'
                if os.path.exists(dict_path):
                    try:
                        spell.word_frequency.load_text_file(dict_path)
                    except Exception as e:
                        logging.warning(
                            f"Could not load British English dictionary: {e}")
                _SHARED_SPELL_CHECKER = spell
    return _SHARED_SPELL_CHECKER


class SpellCheckHighlighter(QSyntaxHighlighter):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.spell = _get_shared_spell_checker()

        # Format for misspelled words
        self.error_format = QTextCharFormat()
        self.error_format.setUnderlineStyle(
            QTextCharFormat.SpellCheckUnderline)
        self.error_format.setUnderlineColor(QColor("red"))

    def highlightBlock(self, text):
        if not text:
            return

        # Split text into words, removing punctuation
        words = _WORD_RE.finditer(text)

        for match in words:
            word = match.group()
            # If word is misspelled
            if word.lower() not in self.spell:
                # spellchecker sometimes doesn't like single characters or specific cases
                # we do a basic check
                if len(word) > 1 and word not in self.spell.known([word.lower()]):
                    self.setFormat(match.start(), match.end() -
                                   match.start(), self.error_format)
