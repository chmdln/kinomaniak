"""Word maps: source data (OMDb now, Kaggle/TMDB later for Epic) -> catalog words.

The catalog (films.json) uses only the Russian words on the right-hand side.
Conversion is plain code, never a model: an unknown source word is an error,
so every new translation is added here by hand and reviewed.
"""

# Source genre -> catalog genre. None = drop this genre.
GENRES = {
    "Action": "боевик",
    "Adventure": "приключения",
    "Animation": "мультфильм",
    "Biography": "биография",
    "Comedy": "комедия",
    "Crime": "криминал",
    "Documentary": "документальный",
    "Drama": "драма",
    "Family": "семейный",
    "Fantasy": "фэнтези",
    "Film-Noir": "нуар",
    "History": "исторический",
    "Horror": "ужасы",
    "Music": "музыка",
    "Musical": "мюзикл",
    "Mystery": "детектив",
    "Romance": "мелодрама",
    "Sci-Fi": "фантастика",
    "Sport": "спорт",
    "Thriller": "триллер",
    "War": "военный",
    "Western": "вестерн",
    "Short": None,
    # TMDB / Kaggle spellings (Epic)
    "Science Fiction": "фантастика",
    "TV Movie": None,
    "Foreign": None,
}

COUNTRIES = {
    "United States": "США",
    "United Kingdom": "Великобритания",
    "Soviet Union": "СССР",
    "Russia": "Россия",
    "Kazakhstan": "Казахстан",
    "France": "Франция",
    "Germany": "Германия",
    "West Germany": "ФРГ",
    "Italy": "Италия",
    "Spain": "Испания",
    "Canada": "Канада",
    "Japan": "Япония",
    "South Korea": "Южная Корея",
    "China": "Китай",
    "Mongolia": "Монголия",
    "Poland": "Польша",
    "Switzerland": "Швейцария",
    "Hungary": "Венгрия",
    "Jordan": "Иордания",
    "Mexico": "Мексика",
    "India": "Индия",
    "Netherlands": "Нидерланды",
    "Malta": "Мальта",
    "Morocco": "Марокко",
    "Hong Kong": "Гонконг",
}

LANGUAGES = {
    "English": "английский",
    "Russian": "русский",
    "Kazakh": "казахский",
    "French": "французский",
    "German": "немецкий",
    "Italian": "итальянский",
    "Spanish": "испанский",
    "Latin": "латынь",
    "Japanese": "японский",
    "Korean": "корейский",
    "Mandarin": "китайский",
    "Mongolian": "монгольский",
    "Greenlandic": "гренландский",
    "Swahili": "суахили",
    "Xhosa": "коса",
    "Zulu": "зулу",
    "Hebrew": "иврит",
    "Czech": "чешский",
    "Gaelic": "гэльский",
    "American Sign Language": "американский жестовый",
    "Arabic": "арабский",
    "Persian": "персидский",
    "Swedish": "шведский",
    "Cantonese": "кантонский",
}

ALLOWED_GENRES = sorted({ru for ru in GENRES.values() if ru})
ALLOWED_COUNTRIES = sorted(set(COUNTRIES.values()))
ALLOWED_LANGUAGES = sorted(set(LANGUAGES.values()))


def parse_minutes(text: str) -> int | None:
    """'148 min' -> 148; 'N/A' -> None."""
    first = text.split()[0] if text else ""
    return int(first) if first.isdigit() else None


def parse_year(text: str) -> int | None:
    """'2014' -> 2014; '2005–2007' -> 2005; 'N/A' -> None."""
    first = text[:4]
    return int(first) if first.isdigit() else None


def split_list(text: str) -> list[str]:
    """'Drama, Sci-Fi' -> ['Drama', 'Sci-Fi']; 'N/A', 'None', '' -> []."""
    if text in ("N/A", "None", ""):
        return []
    return [part.strip() for part in text.split(",")]


def translate(words: list[str], table: dict, field: str) -> list[str]:
    """Map each word through the table, dropping None and duplicates.

    Raises KeyError naming every unknown word, so they can all be added at once.
    """
    unknown = [w for w in words if w not in table]
    if unknown:
        raise KeyError(f"{field}: no translation for {unknown}, add to vocab.py")
    result = []
    for word in words:
        ru = table[word]
        if ru is not None and ru not in result:
            result.append(ru)
    return result
