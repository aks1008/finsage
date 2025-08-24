import re
import spacy
from typing import Tuple, Dict

class PIIService:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.patterns = {
            'EMAIL': r'[\w\.-]+@[\w\.-]+',
            'PHONE': r'\b\d{10,15}\b',
            'DOB': r'\b\d{2}[/-]\d{2}[/-]\d{4}\b',
            'PAN': r'\b[A-Z]{5}[0-9]{4}[A-Z]\b',
            'UAN': r'\b\d{12}\b',
            'DMAT': r'\b\d{8}\b',
            'BANK': r'\b\d{9,18}\b',
            'CREDIT_CARD': r'\b(?:\d[ -]*?){13,16}\b',
            'SSN': r'\b\d{3}-\d{2}-\d{4}\b',
            'ADDRESS': r'\d+\s+([A-Za-z]+\s?)+',
        }
        self.entity_map = {
            'PERSON': '{{PERSON}}',
            'ORG': '{{ORG}}',
            'GPE': '{{GPE}}',
        }

    def scrub(self, text: str) -> Tuple[str, Dict[str, str]]:
        pii_map = {}
        # Regex-based PII
        for key, pattern in self.patterns.items():
            matches = re.findall(pattern, text)
            for match in matches:
                placeholder = f"{{{{{key}}}}}"
                text = text.replace(match, placeholder)
                pii_map[match] = placeholder
        # spaCy NER
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ in self.entity_map:
                text = text.replace(ent.text, self.entity_map[ent.label_])
                pii_map[ent.text] = self.entity_map[ent.label_]
        return text, pii_map
