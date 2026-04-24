from pathlib import Path

from PIL import Image

from vnc_texture.pipeline import PatternExtractionPipeline


def test_pipeline_stops_early_without_pattern(tmp_path: Path) -> None:
    image_path = tmp_path / "img.jpg"
    Image.new("RGB", (128, 128), (120, 120, 120)).save(image_path)

    sample = {
        "image_id": "food_002",
        "image_analysis": {
            "main_objects": ["bánh chưng", "nguyên liệu"],
            "overall_description": "Cảnh nấu ăn và chuẩn bị nguyên liệu.",
            "visual_details": {"materials": ["lá", "gạo"]},
        },
        "cultural_context": {"cultural_category": "Ẩm thực"},
    }

    result = PatternExtractionPipeline().process_sample(sample, image_path=image_path, output_dir=tmp_path)
    assert result["status"] == "No extractable pattern"
    assert result["pattern_type"] is None
