# Hotel Operations Knowledge Assistant

A RAG app that answers guest and employee questions for three fictional Grand Horizon hotels. All data is sample data.

## Features
- Answers with source citations
- Guest role cannot see employee SOPs
- Compares all three properties
- Understands follow-up questions

**Tech:** Python, Streamlit, ChromaDB, Google Gemini

## Screenshots
![Check-in](docs/screenshots/01_guest_checkin.png)
![Guest blocked](docs/screenshots/02_guest_blocked_sop.png)
![Employee SOP](docs/screenshots/03_employee_sop.png)
![Comparison](docs/screenshots/04_compare_properties.png)
![Follow-up](docs/screenshots/05_followup_rewrite.png)

## How to run
1. `pip install -r requirements.txt`
2. Add your own Gemini API key
3. `streamlit run app.py`
