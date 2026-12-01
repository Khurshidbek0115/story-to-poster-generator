# Story-to-Poster Graphic Generator

An open-source AI graphic design pipeline that transforms any **short story paragraph** or **news article** into a high-resolution **Book Cover** (`--style book`) or **Breaking News Poster** (`--style news`), complete with an **AI Pipeline Analytics Dashboard**.

---

## 1. Project Overview (프로젝트 개요)

Designing visual covers for stories, books, or news articles typically requires manual graphic design and photo curation. **Story-to-Poster Graphic Generator** automates this workflow by chaining **Natural Language Processing (NLP)**, **Zero-Shot Vision-Language Matching (CLIP)**, and **Computer Vision Graphic Rendering (OpenCV)**:

1. **Multi-Task NLP Analysis (`Hugging Face Transformers`):**
   - **Sentiment Analysis (`pipeline("sentiment-analysis")`)** detects the emotional polarity (`POSITIVE` / `NEGATIVE`) and confidence score of the input text, mapping it to a visual mood (`Dark & Suspenseful`, `Uplifting & Heroic`, etc.).
   - **Named Entity Recognition (`pipeline("ner")`)** automatically extracts key **Characters (`PER`)**, **Locations (`LOC`)**, and **Organizations (`ORG`)** to feature on the cover.
   - **Masked Theme Prediction (`pipeline("fill-mask")`)** predicts the top 3 thematic genre keywords for the text using a `<mask>` prompt.
2. **Zero-Shot Visual Background Selection (`Hugging Face CLIP`):**
   - Uses **`CLIPProcessor`** and **`CLIPModel.from_pretrained("openai/clip-vit-base-patch32")`** to match the story's inferred mood, themes, and locations against a library of background artworks (`assets/backgrounds/`) via `.logits_per_image.softmax(dim=1)`.
3. **Computer Vision Scene Metrics & Graphic Rendering (`OpenCV`):**
   - Inspects image tensor shapes `(H, W, C)`, **BGR** channel averages, grayscale conversion (`cv2.cvtColor`), and **Canny Edge Density (`cv2.Canny`)**.
   - Performs center-cropping via NumPy array slicing (`img[y1:y2, x1:x2].copy()`), resizing (`cv2.resize` with `cv2.INTER_AREA`), Gaussian blur glassmorphism panels (`cv2.GaussianBlur`), and multi-layer typography rendering (`cv2.rectangle`, `cv2.line`, `cv2.circle`, `cv2.putText`).
4. **Custom Python Package Architecture (`core/`):**
   - Organized as a modular Python package (`core/__init__.py` with `__all__`) separating NLP analysis, CLIP vision matching, and OpenCV poster rendering.

```mermaid
flowchart LR
    A["Input Text<br/>(Story or News Article)"] --> B["core/nlp_analyzer.py<br/>HF Sentiment + NER + Fill-Mask"]
    B --> C["core/clip_selector.py<br/>HF CLIP Zero-Shot BG Matcher"]
    C --> D["core/poster_renderer.py<br/>OpenCV Layout & Typography"]
    D --> E["main.py<br/>Poster + AI Analytics Dashboard"]
```

---

## 2. Demo & Example Outputs (데모 및 실행 예시)

### Demo 1: Sci-Fi Thriller Book Cover (`--style book`)
- **Input Text:** `assets/samples/sample_story.txt` (*"Detective Minjun walked through the rain-soaked streets of Seoul as neon holograms flickered above Gachon Tower..."*)
- **AI Pipeline Output (Book Cover + Side-by-Side Analytics Dashboard):**

![Sci-Fi Book Cover Dashboard](assets/demos/demo_book_scifi_dashboard.jpg)

---

### Demo 2: Uplifting Adventure Book Cover (`--style book`)
- **Input Text:** *"After months of joyful preparation in Jeju Island, young explorer Sora and Professor Daniel Kim reached the golden summit at dawn..."*

![Adventure Book Cover Dashboard](assets/demos/demo_book_adventure_dashboard.jpg)

---

### Demo 3: Breaking Tech News Poster (`--style news`)
- **Input Text:** `assets/samples/sample_news.txt` (*"Researchers at Gachon University in Seongnam announced a remarkable open-source breakthrough combining Hugging Face Transformers and OpenCV..."*)

![Tech News Poster Dashboard](assets/demos/demo_news_tech_dashboard.jpg)

---

## 3. Repository Structure (디렉토리 구조)

```text
story-to-poster-generator/
├── README.md                     # Project documentation, demos, install & run guide
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore rules
├── requirements.txt              # Required packages and minimum versions
├── main.py                       # CLI orchestrator & demo runner
├── core/                         # Custom Python Package
│   ├── __init__.py               # Defines __all__ = ['nlp_analyzer', 'clip_selector', 'poster_renderer']
│   ├── nlp_analyzer.py           # HF Sentiment Analysis, NER & Fill-Mask pipelines
│   ├── clip_selector.py          # HF CLIP zero-shot image matcher & OpenCV metrics
│   └── poster_renderer.py        # OpenCV Book Cover, News Poster & Dashboard renderer
├── tests/                        # Module verification & unit test scripts
│   ├── __init__.py
│   ├── test_nlp.py               # Tests for NLP sentiment, NER, and fill-mask pipelines
│   ├── test_clip.py              # Tests for CLIP zero-shot background selection & OpenCV metrics
│   └── test_renderer.py          # Tests for Book Cover, News Poster, and Dashboard rendering
└── assets/
    ├── backgrounds/              # Candidate background scenes scored by CLIP
    ├── samples/                  # Sample input .txt files (story & news)
    └── demos/                    # Generated output posters & AI dashboards
```

---

## 4. Used Packages & Versions (사용한 패키지와 버전 및 설치 안내)

### Tested Environment
- **Python:** `3.10+` (Tested on `Python 3.14.6` via Anaconda/Miniconda)
- **Required Packages:**

| Package | Tested Version | Minimum Version | Purpose |
| :--- | :---: | :---: | :--- |
| `opencv-python` | `5.0.0.93` | `>= 4.8.0` | Image reading/saving, cropping, Canny edges, Gaussian blur, typography rendering |
| `transformers` | `5.22.1` | `>= 4.40.0` | Hugging Face `sentiment-analysis`, `ner`, `fill-mask`, and `CLIP` models |
| `torch` | `2.15.0` | `>= 2.2.0` | PyTorch backend for Hugging Face Transformers & CLIP inference |
| `numpy` | `2.4.6` | `>= 1.26.0` | 3D image tensor operations & procedural background generation |
| `pillow` | `12.3.0` | `>= 10.0.0` | RGB image bridge for `CLIPProcessor` |

### Installation Instructions (설치 방법)

```bash
# 1. Clone the repository
git clone https://github.com/Khurshidbek0115/story-to-poster-generator.git
cd story-to-poster-generator

# 2. (Optional) Create and activate a Conda virtual environment
conda create -n oss python=3.11 -y
conda activate oss

# 3. Install required packages
pip install -r requirements.txt
```

---

## 5. How to Run (실행 방법)

### A. Run the Built-in Showcase Demo Suite (Generates All Demo Images)
```bash
python main.py --demo
```
This automatically generates the candidate backgrounds in `assets/backgrounds/` and outputs both standalone posters and side-by-side AI Analytics Dashboards into `assets/demos/`.

### B. Generate a Book Cover from a Text File (`--style book`)
```bash
python main.py --file assets/samples/sample_story.txt --style book --title "Echoes of Neo-Seoul" --output assets/demos/my_book_cover.jpg
```

### C. Generate a Breaking News Poster from a Text File (`--style news`)
```bash
python main.py --file assets/samples/sample_news.txt --style news --title "Gachon AI Lab Breakthrough" --output assets/demos/my_news_poster.jpg
```

### D. Generate Both Book Cover & News Poster from Custom Inline Text (`--style both`)
```bash
python main.py --style both --title "The Mystery of London" --text "Sherlock Holmes and Dr. Watson investigated a mysterious disappearance near the River Thames in London as Scotland Yard warned of a shadowy syndicate."
```

### E. Display Output Window Interactively (`--show`)
Add `--show` to open the final poster in an OpenCV window (`cv2.imshow` / `cv2.waitKey(0)`):
```bash
python main.py --file assets/samples/sample_story.txt --style book --show
```

---

## 6. References (참고 자료)

1. **Course Lecture Notes:** Prof. JaKeoung Koo, *Open Source SW*, Gachon University.
2. **Hugging Face Transformers Documentation:** [https://huggingface.co/docs/transformers/main_classes/pipelines](https://huggingface.co/docs/transformers/main_classes/pipelines)
3. **Pre-trained Models Used (via Hugging Face Hub):**
   - Sentiment Analysis: [`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
   - Named Entity Recognition (NER): [`dbmdz/bert-large-cased-finetuned-conll03-english`](https://huggingface.co/dbmdz/bert-large-cased-finetuned-conll03-english)
   - Masked Language Modeling (`fill-mask`): [`distilbert/distilroberta-base`](https://huggingface.co/distilbert/distilroberta-base)
   - Zero-Shot Vision-Language Matching (CLIP): [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) (Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021).
4. **OpenCV-Python Documentation:** [https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
5. **License:** Released under the [MIT License](LICENSE).
