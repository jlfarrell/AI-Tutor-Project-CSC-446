# AI Tutor Presentation Setup

## Files
- `ai_tutor_app.py`: live tutor GUI with retrieval + proctor
- `ai_tutor_retriever.py`: retrieval helper for Chroma
- `build_vector_db_local.py`: local vector DB builder from chunk JSONL files
- `.env.example`: environment variable template
- `requirements_presentation.txt`: dependencies for the live demo

## Suggested project layout

```text
AI_Tutor_Project/
│
├── ai_tutor_app.py
├── ai_tutor_retriever.py
├── build_vector_db_local.py
├── requirements_presentation.txt
├── .env
├── processed/
│   └── chunks/
└── vector_db_openai/
```

## Setup
1. Create a virtual environment.
2. Install dependencies: `pip install -r requirements_presentation.txt`
3. Copy `.env.example` to `.env` and add your real API key.
4. Copy your chunk `.jsonl` files into `processed/chunks/`.
5. Run `python build_vector_db_local.py`.
6. Run `python ai_tutor_app.py`.

## Notes
- Use the same chunk JSONL files you already generated.
- The app assumes the Chroma collection name is `ai_tutor_course_chunks_openai`.
- If you already built the DB once and do not want to rebuild, set `FORCE_REBUILD=false` in `.env`.
