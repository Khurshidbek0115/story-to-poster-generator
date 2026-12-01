import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core import clip_selector, poster_renderer


def _build_sample_inputs():
    bg_dir = os.path.join("assets", "backgrounds")
    paths = clip_selector.ensure_sample_backgrounds(bg_dir)
    metrics = clip_selector.analyze_image_cv_metrics(paths[0])

    nlp_sample = {
        "title": "Echoes of Neo-Seoul",
        "raw_text": "Detective Minjun walked through the rain-soaked streets of Seoul.",
        "style": "book",
        "sentiment": {"label": "NEGATIVE", "score": 0.85, "mood": "Dark & Suspenseful"},
        "entities": {"PER": ["Minjun"], "LOC": ["Seoul"], "ORG": ["CyberCore Corp"], "MISC": []},
        "themes": [{"keyword": "Redemption", "score": 0.22}, {"keyword": "Survival", "score": 0.14}],
        "clip_query": "a dark & suspenseful visual scene set in Seoul",
    }
    clip_sample = {
        "selected_path": paths[0],
        "selected_filename": os.path.basename(paths[0]),
        "selected_score": 0.95,
        "clip_query": nlp_sample["clip_query"],
        "cv_metrics": metrics,
        "all_rankings": [
            {"path": paths[0], "filename": os.path.basename(paths[0]), "clip_score": 0.95, "cv_metrics": metrics}
        ],
    }
    return nlp_sample, clip_sample


def test_render_book_and_news() -> None:
    nlp_sample, clip_sample = _build_sample_inputs()

    book_img = poster_renderer.render_book_cover(nlp_sample, clip_sample)
    assert book_img.shape == (1120, 800, 3)

    news_img = poster_renderer.render_news_poster(nlp_sample, clip_sample)
    assert news_img.shape == (1080, 960, 3)

    dash_img = poster_renderer.attach_ai_analytics_dashboard(book_img, nlp_sample, clip_sample)
    assert dash_img.shape == (1120, 1340, 3)
    print("Poster renderer tests passed:", book_img.shape, news_img.shape, dash_img.shape)


if __name__ == "__main__":
    test_render_book_and_news()
