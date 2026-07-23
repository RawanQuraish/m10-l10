"""spaCy-backed entity extraction."""

from .models import Entity


def extract_entities(text: str, nlp) -> list[Entity]:
    """Run spaCy NER and return entities ordered by start."""

    doc = nlp(text)

    entities = [
        Entity(
            text=ent.text,
            label=ent.label_,
            start=ent.start_char,
            end=ent.end_char,
        )
        for ent in doc.ents
    ]

    entities.sort(key=lambda e: e.start)

    return entities