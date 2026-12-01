# Story-to-Poster Graphic Generator

Automatically turns any short story or news article into a **Book Cover** or **Breaking News Poster**, paired with an AI analysis summary.

---

## 1. Overview (프로젝트 개요)

Given plain text, the program runs a 3-step AI pipeline:

1. **Analyze Text (`core/nlp_analyzer.py`)** — Detects the mood (positive/negative), extracts key people/places/organizations, and predicts theme keywords using Hugging Face Transformers.
2. **Pick a Background (`core/clip_selector.py`)** — Matches the story's mood and themes to the best background image in `assets/backgrounds/` using OpenAI CLIP.
3. **Render the Poster (`core/poster_renderer.py`)** — Draws the final Book Cover or News Poster with layout panels, typography, and an AI analytics dashboard using OpenCV.

```text
Text Input  ──▶  NLP Analyzer  ──▶  CLIP Background Matcher  ──▶  OpenCV Poster Renderer
```

---

## 2. Demo Outputs (데모 예시)

### Sci-Fi Book Cover (`--style book`)
![Sci-Fi Book Cover Dashboard](assets/demos/demo_book_scifi_dashboard.jpg)

### Adventure Book Cover (`--style book`)
![Adventure Book Cover Dashboard](assets/demos/demo_book_adventure_dashboard.jpg)

### Breaking News Poster (`--style news`)
![Tech News Poster Dashboard](assets/demos/demo_news_tech_dashboard.jpg)

---

## 3. Project Structure

```text
story-to-poster-generator/
├── main.py              # Main CLI program
├── core/                # Custom Python package
│   ├── nlp_analyzer.py  # Sentiment, NER & theme prediction
│   ├── clip_selector.py # CLIP background matching & OpenCV metrics
│   └── poster_renderer.py # Book cover, news poster & dashboard drawing
├── tests/               # Unit tests for each core module
├── assets/              # Backgrounds, sample texts, and demo outputs
└── requirements.txt     # Required Python packages
```

---

## 4. Packages & Installation (설치 방법)

Tested on **Python 3.10+** (verified with Python `3.14.6`).

| Package | Version | Role |
| :--- | :--- | :--- |
| `opencv-python` | `5.0.0.93` (`>= 4.8.0`) | Image processing and poster rendering |
| `transformers` | `5.22.1` (`>= 4.40.0`) | Hugging Face NLP and CLIP models |
| `torch` | `2.15.0` (`>= 2.2.0`) | Deep learning backend |
| `numpy` | `2.4.6` (`>= 1.26.0`) | Image array operations |
| `pillow` | `12.3.0` (`>= 10.0.0`) | Image loading for CLIP |

```bash
git clone https://github.com/Khurshidbek0115/story-to-poster-generator.git
cd story-to-poster-generator
pip install -r requirements.txt
```

---

## 5. How to Run (실행 방법)

**Run all built-in demos (saves images to `assets/demos/`):**
```bash
python main.py --demo
```

**Generate a Book Cover from a text file:**
```bash
python main.py --file assets/samples/sample_story.txt --style book --title "Echoes of Neo-Seoul"
```

**Generate a News Poster from a text file:**
```bash
python main.py --file assets/samples/sample_news.txt --style news --title "Gachon AI Lab Breakthrough"
```

**Generate both styles from custom text (add `--show` to preview in a window):**
```bash
python main.py --style both --title "The Mystery of London" --text "Sherlock Holmes investigated a mysterious case in London." --show
```

---

## 6. References (참고 자료)

- [Hugging Face Transformers](https://huggingface.co/docs/transformers) — Models used: `distilbert-base-uncased-finetuned-sst-2-english`, `bert-large-cased-finetuned-conll03-english`, `distilroberta-base`, and `openai/clip-vit-base-patch32`
- [OpenCV-Python Documentation](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- Course Material: Prof. JaKeoung Koo, *Open Source SW*, Gachon University
- License: [MIT License](LICENSE)
