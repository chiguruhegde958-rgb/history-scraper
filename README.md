# History Events Scraper — Internship Progress

## Status (as of today)
- ✅ Implemented and tested `scraper.py` which scrapes historical events from Wikipedia year pages using the MediaWiki API.
- ✅ Produced `history_events_sample.csv` (sample rows included) to demonstrate output format.
- ✅ Verified scraping runs locally with: `python3 scraper.py`.

## What is included in this repository
- `scraper.py` — scraper script (tested).
- `history_events_sample.csv` — sample output (first ~50 rows).
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes secrets & large files.

## What I will implement next (tomorrow)
- Generate embeddings for `ai_abstract` (local LLM or OpenAI).
- Upsert documents to MongoDB Atlas (Flex) with `ai_embedding` field.
- Create Atlas vector index and a Flask backend + simple frontend to query top-10 results.

## How to run scraper locally
1. Create & activate virtualenv:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
