"""Build films.json from OMDb (IMDb data) for every film in data/.

Inputs
  data/films_list.json   international films: id, imdb, Russian title,
                         expect_title/expect_year (only to catch a wrong IMDb id)
  data/kz.json           Kazakh films: id, imdb, Russian title, Russian genres,
                         description, crosscheck (Wikipedia values, report only)
  data/descriptions.json optional {id: description}, written by the description pass

An entry may carry "override": {"year": ..., "minutes": ..., "why": "..."} with a value
read by hand from the cited IMDb page where OMDb differs from that page or is empty.

Year, runtime, countries and languages always come from OMDb. Responses are cached
in data/raw/omdb/<imdb>.json (response body only, never the request URL with the key).

Run from the project root:
      uv run tools/build_films.py            (uses cache, fetches only missing films)
      uv run tools/build_films.py --refresh  (fetches everything again)
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

import vocab

ROOT = Path(__file__).parent.parent  # project root (this file is in tools/)
DATA = ROOT / "data"
CACHE = DATA / "raw" / "omdb"
OUT = ROOT / "films.json"


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_omdb(imdb: str, key: str, refresh: bool) -> dict:
    """Return the OMDb record for an IMDb id, from cache when possible."""
    cached = CACHE / f"{imdb}.json"
    if cached.exists() and not refresh:
        return load_json(cached)
    query = urllib.parse.urlencode({"i": imdb, "plot": "full", "apikey": key})
    try:
        with urllib.request.urlopen(f"https://www.omdbapi.com/?{query}", timeout=20) as resp:
            record = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # str(e) has no URL, so the key is not printed
        return {"Response": "False", "Error": f"HTTP {e.code}"}
    except urllib.error.URLError as e:
        return {"Response": "False", "Error": f"network: {e.reason}"}
    if record.get("Response") == "True":  # never cache errors
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    time.sleep(0.2)
    return record


def build_film(entry: dict, omdb: dict, kazakh: bool, descriptions: dict,
               errors: list, warnings: list, dropped: list, overrides: list) -> dict | None:
    """errors block writing films.json; dropped films are only reported."""
    fid = entry["id"]
    if omdb.get("Response") != "True":
        errors.append(f"{fid}: OMDb error: {omdb.get('Error')}")
        return None

    year = vocab.parse_year(omdb.get("Year", ""))
    minutes = vocab.parse_minutes(omdb.get("Runtime", ""))

    # Override: a value read by hand from the cited IMDb page where OMDb differs or is empty.
    override = entry.get("override", {})
    if override:
        if not override.get("why"):
            errors.append(f"{fid}: override without 'why'")
            return None
        for name, omdb_value in [("year", year), ("minutes", minutes)]:
            if name in override:
                overrides.append(f"{fid}: {name} {omdb_value} -> {override[name]} ({override['why']})")
        year = override.get("year", year)
        minutes = override.get("minutes", minutes)

    if year is None or minutes is None:
        dropped.append(f"{fid}: OMDb has no year/runtime "
                       f"(Year={omdb.get('Year')!r}, Runtime={omdb.get('Runtime')!r})")
        return None

    try:
        countries = vocab.translate(vocab.split_list(omdb.get("Country", "")), vocab.COUNTRIES, "country")
        languages = vocab.translate(vocab.split_list(omdb.get("Language", "")), vocab.LANGUAGES, "language")
        if kazakh:
            genres = entry["genres"]
            bad = [g for g in genres if g not in vocab.ALLOWED_GENRES]
            if bad:
                raise KeyError(f"genre: {bad} not in vocab.ALLOWED_GENRES")
        else:
            genres = vocab.translate(vocab.split_list(omdb.get("Genre", "")), vocab.GENRES, "genre")
    except KeyError as e:
        errors.append(f"{fid}: {e.args[0]}")
        return None

    if kazakh and "Казахстан" not in countries:
        dropped.append(f"{fid}: OMDb countries {omdb.get('Country')!r} do not include Kazakhstan")
        return None

    # Cross-checks: report only, never change the data.
    if not kazakh:
        if omdb.get("Title", "").casefold() != entry["expect_title"].casefold():
            warnings.append(f"{fid}: title OMDb {omdb.get('Title')!r} vs expected {entry['expect_title']!r}")
        if year != entry["expect_year"]:
            warnings.append(f"{fid}: year OMDb {year} vs expected {entry['expect_year']}")
    else:
        cc = entry.get("crosscheck", {})
        omdb_countries = set(vocab.split_list(omdb.get("Country", "")))
        omdb_languages = set(vocab.split_list(omdb.get("Language", "")))
        for name, ours, theirs in [("year", year, cc.get("year")),
                                   ("minutes", minutes, cc.get("minutes")),
                                   ("countries", omdb_countries, set(cc.get("countries", []))),
                                   ("languages", omdb_languages, set(cc.get("languages", [])))]:
            if theirs not in (None, set()) and ours != theirs:
                warnings.append(f"{fid}: {name} OMDb {sorted(ours) if isinstance(ours, set) else ours} "
                                f"vs Wikipedia {sorted(theirs) if isinstance(theirs, set) else theirs}")

    description = descriptions.get(fid) or entry.get("description", "")
    return {
        "id": fid,
        "title": entry["title"],
        "year": year,
        "minutes": minutes,
        "genres": genres,
        "countries": countries,
        "languages": languages,
        "description": description,
        "source": f"https://www.imdb.com/title/{entry['imdb']}/",
    }


def main() -> int:
    load_dotenv(ROOT / ".env")
    key = os.getenv("OMDB_API_KEY")
    if not key:
        print("OMDB_API_KEY is not set in .env")
        return 1
    refresh = "--refresh" in sys.argv

    intl = load_json(DATA / "films_list.json")
    kz = load_json(DATA / "kz.json")
    descriptions = load_json(DATA / "descriptions.json", {})

    errors: list[str] = []
    warnings: list[str] = []
    dropped: list[str] = []
    overrides: list[str] = []
    films = []
    for entries, kazakh in [(intl, False), (kz, True)]:
        for entry in entries:
            omdb = fetch_omdb(entry["imdb"], key, refresh)
            film = build_film(entry, omdb, kazakh, descriptions, errors, warnings, dropped, overrides)
            if film:
                films.append(film)

    # Review table
    print(f"{'id':6} {'title':38} {'year':4} {'min':>3}  countries | languages | genres")
    for f in films:
        print(f"{f['id']:6} {f['title'][:38]:38} {f['year']} {f['minutes']:>3}  "
              f"{', '.join(f['countries'])} | {', '.join(f['languages'])} | {', '.join(f['genres'])}")

    ids = [f["id"] for f in films]
    n_kz = sum("Казахстан" in f["countries"] for f in films)
    n_desc = sum(bool(f["description"]) for f in films)
    print(f"\nFilms: {len(films)} (need 40-60), Kazakhstan: {n_kz} (need >=5), "
          f"with description: {n_desc}, duplicate ids: {len(ids) - len(set(ids))}")

    if overrides:
        print(f"\nOVERRIDES ({len(overrides)}), value from the IMDb page instead of OMDb:")
        for o in overrides:
            print("  " + o)
    if dropped:
        print(f"\nDROPPED ({len(dropped)}):")
        for d in dropped:
            print("  " + d)
    if warnings:
        print(f"\nCROSS-CHECK WARNINGS ({len(warnings)}), review by hand:")
        for w in warnings:
            print("  " + w)
    if errors:
        print(f"\nERRORS ({len(errors)}), films.json NOT written:")
        for e in errors:
            print("  " + e)
        return 1

    OUT.write_text(json.dumps(films, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
