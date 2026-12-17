"""Small, dependency-free helpers for quote preprocessing."""


MOOD_MAPPING = {
    "angry": "calm",
    "stressed": "motivated",
    "sad": "hopeful",
    "frustrated": "relaxed",
    "lonely": "loved",
    "anxious": "peaceful",
    "happy": "joyful",
    "bliss": "elevated",
    "motivated": "unstoppable",
    "relaxed": "peaceful",
}


def clean_text(text):
    """Lowercase text, replace line breaks with spaces, and trim whitespace."""
    return text.lower().replace("\n", " ").strip()


def transform_mood(mood):
    """Map selected moods to their quote-generation counterpart."""
    normalized_mood = mood.lower()
    return MOOD_MAPPING.get(normalized_mood, mood)
