import argparse
import os
import sys
from typing import Dict, Any, List
import cv2

from core import nlp_analyzer, clip_selector, poster_renderer


SAMPLE_INPUTS: List[Dict[str, str]] = [
    {
        "id": "book_scifi",
        "style": "book",
        "title": "Echoes of Neo-Seoul",
        "text": (
            "Detective Minjun walked through the rain-soaked streets of Seoul as neon holograms "
            "flickered above Gachon Tower. Inside the secret laboratory of CyberCore Corp, "
            "Dr. Elena Vance discovered an ancient artificial intelligence that could either "
            "destroy humanity or save the city from total collapse. Despite the terrifying danger "
            "lurking in the shadows, a dangerous conspiracy threatened every survivor."
        ),
    },
    {
        "id": "book_adventure",
        "style": "book",
        "title": "Sunrise Over Hallasan",
        "text": (
            "After months of joyful preparation in Jeju Island, young explorer Sora and Professor "
            "Daniel Kim reached the golden summit at dawn. Inspired by the breathtaking beauty of "
            "nature and the warm support of the Global Heritage Foundation, their remarkable "
            "journey brought hope, friendship, and triumph to every village along the coast."
        ),
    },
    {
        "id": "news_tech",
        "style": "news",
        "title": "Gachon AI Lab Unveils Breakthrough Vision System",
        "text": (
            "Researchers at Gachon University in Seongnam announced a remarkable open-source "
            "breakthrough combining Hugging Face Transformers and OpenCV computer vision. "
            "Led by Dr. Jihoon Park in collaboration with OpenAI and Google engineers in California, "
            "the new visual intelligence platform empowers students and developers worldwide with "
            "fast, reliable, and inspiring creative tools."
        ),
    },
]


def run_pipeline(
    text: str,
    style: str = "book",
    title: str = "",
    bg_dir: str = "assets/backgrounds",
    output_path: str = "assets/demos/output_poster.jpg",
    save_dashboard: bool = True,
) -> Dict[str, Any]:
    print("=" * 72)
    print(f"[Stage 1/3] Running Hugging Face NLP Pipelines (style='{style}')...")
    nlp_res = nlp_analyzer.analyze_text_pipeline(text=text, style=style, custom_title=title)
    print(f"  -> Title     : {nlp_res['title']}")
    print(f"  -> Sentiment : {nlp_res['sentiment']['label']} ({nlp_res['sentiment']['score']:.2%}) | Mood: {nlp_res['sentiment']['mood']}")
    print(f"  -> Entities  : PER={nlp_res['entities']['PER']}, LOC={nlp_res['entities']['LOC']}, ORG={nlp_res['entities']['ORG']}")
    print(f"  -> Themes    : {[t['keyword'] for t in nlp_res['themes']]}")

    print(f"\n[Stage 2/3] Matching Best Background with Hugging Face CLIP...")
    clip_res = clip_selector.select_best_background_clip(nlp_res, bg_dir=bg_dir)
    print(f"  -> CLIP Query: \"{clip_res['clip_query']}\"")
    print(f"  -> Selected  : {clip_res['selected_filename']} (CLIP score: {clip_res['selected_score']:.2%})")
    print(f"  -> OpenCV    : {clip_res['cv_metrics']['height']}x{clip_res['cv_metrics']['width']} BGR | Canny Edge Density: {clip_res['cv_metrics']['edge_density_pct']}%")

    print(f"\n[Stage 3/3] Rendering '{style.upper()}' Graphic with OpenCV...")
    if style == "news":
        poster_img = poster_renderer.render_news_poster(nlp_res, clip_res)
    else:
        poster_img = poster_renderer.render_book_cover(nlp_res, clip_res)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, poster_img)
    print(f"  -> Saved Poster   : {output_path}")

    dashboard_path = ""
    if save_dashboard:
        base_no_ext, ext = os.path.splitext(output_path)
        dashboard_path = f"{base_no_ext}_dashboard{ext}"
        dash_img = poster_renderer.attach_ai_analytics_dashboard(poster_img, nlp_res, clip_res)
        cv2.imwrite(dashboard_path, dash_img)
        print(f"  -> Saved Dashboard: {dashboard_path}")

    print("=" * 72)
    return {
        "poster_path": output_path,
        "dashboard_path": dashboard_path,
        "nlp": nlp_res,
        "clip": clip_res,
    }


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visual Book Cover & News Poster Generator from Text (Hugging Face NLP + CLIP + OpenCV)"
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Input story paragraph or news article text.",
    )
    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="Path to a .txt file containing the story or news article.",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["book", "news", "both"],
        default="book",
        help="Poster layout mode: 'book' (Book Cover), 'news' (News Poster), or 'both'.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional custom title or headline (auto-generated if omitted).",
    )
    parser.add_argument(
        "--bg-dir",
        type=str,
        default="assets/backgrounds",
        help="Directory containing candidate background images for CLIP selection.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="assets/demos/custom_output.jpg",
        help="Output image file path.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in showcase demos (Book Covers + News Poster) and save to assets/demos/.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the generated poster in an OpenCV window (cv2.imshow).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])

    if args.demo or (not args.text and not args.file):
        print("Running built-in Demo Suite (generating Book Covers & News Poster)...\n")
        for sample in SAMPLE_INPUTS:
            out_file = os.path.join("assets", "demos", f"demo_{sample['id']}.jpg")
            run_pipeline(
                text=sample["text"],
                style=sample["style"],
                title=sample["title"],
                bg_dir=args.bg_dir,
                output_path=out_file,
                save_dashboard=True,
            )
        return

    input_text = args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            input_text = f.read().strip()

    if args.style == "both":
        base_no_ext, ext = os.path.splitext(args.output)
        res_book = run_pipeline(
            text=input_text,
            style="book",
            title=args.title,
            bg_dir=args.bg_dir,
            output_path=f"{base_no_ext}_book{ext}",
            save_dashboard=True,
        )
        res_news = run_pipeline(
            text=input_text,
            style="news",
            title=args.title,
            bg_dir=args.bg_dir,
            output_path=f"{base_no_ext}_news{ext}",
            save_dashboard=True,
        )
        last_path = res_news["poster_path"]
    else:
        res = run_pipeline(
            text=input_text,
            style=args.style,
            title=args.title,
            bg_dir=args.bg_dir,
            output_path=args.output,
            save_dashboard=True,
        )
        last_path = res["poster_path"]

    if args.show:
        img = cv2.imread(last_path)
        cv2.imshow("Story-to-Poster Generator", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
