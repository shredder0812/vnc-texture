from vnc_texture.filtering import PatternPresenceFilter


def test_banh_chung_scene_is_rejected() -> None:
    sample = {
        "image_id": "food_001",
        "image_analysis": {
            "main_objects": ["bánh chưng", "lá dong", "nồi"],
            "overall_description": "Cảnh chuẩn bị nguyên liệu nấu ăn truyền thống.",
            "visual_details": {"materials": ["lá", "gạo", "thịt"]},
        },
        "cultural_context": {
            "cultural_category": "Ẩm thực",
            "historical_context": "Món ăn ngày Tết",
        },
    }

    result = PatternPresenceFilter().evaluate(sample)
    assert result.has_pattern is False
    assert result.reason == "No extractable pattern"


def test_ceramic_scene_is_positive() -> None:
    sample = {
        "image_id": "ceramic_001",
        "image_analysis": {
            "main_objects": ["đồ gốm", "hoa văn", "lọ"],
            "overall_description": "Bề mặt đồ gốm có hoa văn trang trí lặp lại.",
            "visual_details": {"materials": ["ceramic", "men gốm"]},
        },
        "cultural_context": {
            "cultural_category": "Thủ công mỹ nghệ",
            "historical_context": "gốm truyền thống",
        },
    }

    result = PatternPresenceFilter().evaluate(sample)
    assert result.has_pattern is True
    assert len(result.prompts) >= 1
