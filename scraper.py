# scraper.py
# Complete MediaWiki-API-based Wikipedia year events scraper (ready-to-run).
#
# Output: history_events.csv with columns:
# id,title,year,event_date,location,country,period_era,people_involved,source_name,source_url,raw_summary,ai_abstract
#
# Notes:
# - Uses MediaWiki API (robust vs HTML scraping).
# - Uses link-category heuristics to fill people, places, countries.
# - Caches category lookups to avoid repeated API calls.
# - If you have a local LLM endpoint, you can replace generate_abstract_fallback() with an API call.
#
# Requirements:
# pip install requests beautifulsoup4 pandas tqdm

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
from functools import lru_cache
from tqdm import tqdm

# ---------------- CONFIG ----------------
# Years to scrape. Increase range to reach >=100 rows; this range should produce many events.
YEARS = list(range(1800, 1900))
OUTPUT_CSV = "history_events.csv"
USER_AGENT = "InternshipScraper/1.0 (contact: your-email@example.com)"
RATE_LIMIT_SECONDS = 0.6   # polite delay between API requests
# ----------------------------------------

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


# ---------------- MediaWiki helpers ----------------
def get_sections_for_page(title):
    """
    Return list of sections for a page using action=parse&prop=sections.
    """
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "parse", "page": str(title), "prop": "sections", "format": "json"}
    r = SESSION.get(url, params=params, timeout=20)
    r.raise_for_status()
    j = r.json()
    # sections might be missing for redirects or odd pages
    return j.get("parse", {}).get("sections", [])


def fetch_section_html(title, section_index):
    """
    Fetch section HTML (prop=text) for a page section index.
    """
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "parse", "page": str(title), "section": str(section_index), "prop": "text", "format": "json"}
    r = SESSION.get(url, params=params, timeout=20)
    r.raise_for_status()
    j = r.json()
    return j.get("parse", {}).get("text", {}).get("*", "")


# ---------------- Category & link heuristics ----------------
@lru_cache(maxsize=20000)
def _get_page_categories_cached(title):
    """
    Low-level cached call to get categories for a wiki page title.
    """
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "titles": str(title), "prop": "categories", "cllimit": "max", "format": "json"}
    try:
        r = SESSION.get(url, params=params, timeout=20)
        r.raise_for_status()
        j = r.json()
        cats = []
        pages = j.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            for c in page.get("categories", []) if page.get("categories") else []:
                cats.append(c.get("title", ""))
        return [c.lower() for c in cats]
    except Exception:
        return []


def get_page_categories(title):
    """
    Public wrapper. Accepts titles with or without '/wiki/' prefix and returns category list (lowercased).
    """
    if not title:
        return []
    if title.startswith("/wiki/"):
        title = title.split("/wiki/")[-1]
    # API expects underscores for multi-word titles, but query handles spaces too.
    return _get_page_categories_cached(title)


def classify_entity_from_categories(cat_list):
    """
    Return 'person' | 'place' | 'country' | None based on category indicators.
    """
    if not cat_list:
        return None

    person_indicators = [
        'births', 'deaths', 'biography', 'actors', 'actresses', 'politicians',
        'presidents', 'novelists', 'scientists', 'poets', 'military personnel',
        'people', 'saints', 'kings', 'queens', 'emperors', 'generals', 'rugby players',
        'footballers', 'cricketers'
    ]
    for ind in person_indicators:
        for c in cat_list:
            if ind in c:
                return 'person'

    country_indicators = ['sovereign states', 'countries', 'countries of', 'countries and territories', 'republics', 'kingdoms']
    for ind in country_indicators:
        for c in cat_list:
            if ind in c:
                return 'country'

    place_indicators = ['cities', 'towns', 'villages', 'populated places', 'counties', 'provinces', 'regions', 'geography', 'capitals', 'islands', 'districts', 'municipalities', 'territory', 'parishes']
    for ind in place_indicators:
        for c in cat_list:
            if ind in c:
                return 'place'

    return None


def classify_links_from_li(li_tag):
    """
    Inspect <a> links in a list item <li>. Use categories to classify linked pages into people/places/countries.
    Returns three lists: people_list, places_list, countries_list (display text).
    """
    people = []
    places = []
    countries = []

    anchors = li_tag.find_all('a', href=True)
    for a in anchors:
        href = a['href']
        if not href.startswith("/wiki/"):
            continue
        # ignore common meta links
        if ':' in href.split('/wiki/')[-1]:
            # skip Category:, File:, Help:, etc.
            continue

        title = a.get('title') or href.split("/wiki/")[-1].replace('_', ' ')
        display = a.get_text(strip=True) or title
        # get categories (cached)
        cats = get_page_categories(title)

        role = classify_entity_from_categories(cats)
        # assign by role
        if role == 'person':
            if display not in people:
                people.append(display)
        elif role == 'country':
            if display not in countries:
                countries.append(display)
        elif role == 'place':
            if display not in places:
                places.append(display)
        else:
            # fallback heuristics: short multi-word names likely people
            if ' ' in display and len(display.split()) <= 3 and display[0].isupper():
                if display not in people:
                    people.append(display)

    return people, places, countries


# ---------------- Era detection ----------------
def detect_period_era_from_text(text):
    """
    Rule-based era detection. Extend the era_map if you need more cases.
    """
    text_lower = (text or "").lower()
    era_map = {
        'World War I': ['world war i', '1914', '1918', 'first world war'],
        'World War II': ['world war ii', '1939', '1945', 'second world war'],
        'Victorian': ['victorian', 'queen victoria'],
        'Industrial Revolution': ['industrial revolution', 'industrialisation', 'industrialization'],
        'Renaissance': ['renaissance'],
        'French Revolution': ['french revolution', '1789'],
        'American Civil War': ['american civil war', '1861', '1865'],
        'Independence movements': ['independence', 'became independent', 'declared independence'],
    }
    for era, keys in era_map.items():
        for k in keys:
            if k in text_lower:
                return era
    # fallback: detect ordinal century like "19th century"
    m = re.search(r'(\d{1,2})(st|nd|rd|th)\s+century', text_lower)
    if m:
        return f"{m.group(1)}th Century"
    return ""


# ---------------- Extraction for section HTML ----------------
def extract_events_from_section_html(html, year):
    """
    Parse section HTML and return a list of event dicts with filled heuristic fields.
    """
    soup = BeautifulSoup(html, "html.parser")
    results = []
    ul = soup.find(['ul', 'ol'])
    if not ul:
        return results

    # safe regex for hyphen and en-dash
    date_re = re.compile(r'^([A-Za-z0-9,\s\-\u2013:()]+?)\s+[\u2013-]\s+(.*)$')

    for li in ul.find_all('li', recursive=False):
        try:
            text = ' '.join(li.stripped_strings)
        except Exception:
            continue

        # parse date + summary
        m = date_re.match(text)
        if m:
            event_date_raw = m.group(1).strip()
            summary = m.group(2).strip()
        else:
            event_date_raw = ""
            summary = text

        # categorize links inside the li
        people_list, places_list, countries_list = classify_links_from_li(li)

        # if no countries found, try to parse places for "City, Country" pattern
        if not countries_list and places_list:
            for p in places_list:
                if ',' in p:
                    maybe = p.split(',')[-1].strip()
                    if maybe:
                        countries_list.append(maybe)

        # Fall back to NER-like simple heuristics for people if none found
        if not people_list:
            # if first phrase contains proper names pattern, use it
            first_clause = summary.split(',')[0]
            tokens = first_clause.split()
            if len(tokens) <= 4 and any(t[0].isupper() for t in tokens if t):
                people_list.append(first_clause.strip())

        # construct title (first clause)
        title = summary.split('—')[0].split('–')[0].split(',')[0].split(';')[0].strip()

        results.append({
            "title": title,
            "year": year,
            "event_date": event_date_raw,
            "location": ', '.join(places_list),
            "country": ', '.join(countries_list),
            "period_era": detect_period_era_from_text(summary + " " + title),
            "people_involved": ', '.join(people_list),
            "source_name": "Wikipedia",
            "source_url": f"https://en.wikipedia.org/wiki/{year}",
            "raw_summary": summary
        })

    return results


# ---------------- Abstract generator (fallback) ----------------
def generate_abstract_fallback(text):
    """
    Simple fallback: return the first sentence as the 'AI' abstract.
    Replace this function if you have a local LLM HTTP endpoint.
    """
    if not text:
        return ""
    first_sentence = text.split('. ')[0].strip()
    if not first_sentence.endswith('.'):
        first_sentence = first_sentence + '.'
    return first_sentence


# ---------------- Main scraper flow ----------------
def main():
    rows = []
    uid = 1

    # iterate years
    for y in tqdm(YEARS, desc="Years"):
        try:
            sections = get_sections_for_page(y)
        except Exception as e:
            print(f"Failed to get sections for {y}: {e}")
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        # find Events section
        events_section = None
        for sec in sections:
            sec_anchor = sec.get("anchor", "")
            sec_line = sec.get("line", "")
            if sec_anchor.lower() == "events" or sec_line.strip().lower().startswith("events"):
                events_section = sec
                break
        if not events_section:
            # fallback: search for any section that contains 'events'
            for sec in sections:
                if 'events' in sec.get("anchor", "").lower() or 'events' in sec.get("line", "").lower():
                    events_section = sec
                    break
        if not events_section:
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        sec_index = events_section.get("index")
        if not sec_index:
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        try:
            html = fetch_section_html(y, sec_index)
        except Exception as e:
            print(f"Failed to fetch section HTML for {y} (section {sec_index}): {e}")
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        evs = extract_events_from_section_html(html, y)
        for ev in evs:
            ev["id"] = uid
            uid += 1
            rows.append(ev)

        # polite pause
        time.sleep(RATE_LIMIT_SECONDS)

    print(f"Scraped {len(rows)} candidate events.")

    if len(rows) == 0:
        print("No events found. Check network or try different YEAR range.")
        return

    df = pd.DataFrame(rows)
    cols = ["id", "title", "year", "event_date", "location", "country", "period_era", "people_involved", "source_name", "source_url", "raw_summary"]
    # ensure all cols exist
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]
    df["ai_abstract"] = ""

    # generate abstracts
    for i, row in tqdm(df.iterrows(), total=df.shape[0], desc="Generating abstracts"):
        prompt_text = f"{row['title']}. {row['raw_summary']}"
        df.at[i, "ai_abstract"] = generate_abstract_fallback(prompt_text)
        # tiny delay
        time.sleep(0.01)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
