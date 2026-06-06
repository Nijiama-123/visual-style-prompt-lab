import colorsys

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.cluster import KMeans


st.set_page_config(
    page_title="视觉风格提示词实验室",
    page_icon="🎨",
    layout="centered",
)


KEYWORD_RULES = {
    "color_temperature": {
        "偏冷": ["冷色", "冷色调", "蓝调", "青色", "清冷", "冷静", "海边", "日式清新"],
        "偏暖": ["暖色", "暖色调", "夕阳", "金色", "橙色", "温暖", "复古", "胶片"],
    },
    "tint": {
        "偏绿": ["绿色", "青绿", "森林", "草地", "薄荷", "青色"],
        "偏洋红": ["洋红", "粉色", "紫色", "玫瑰", "品红", "莓果"],
    },
    "tone": {
        "清新": ["清新", "日式", "通透", "空气感", "干净", "自然"],
        "电影感": ["电影感", "cinematic", "大片", "戏剧感"],
        "低饱和": ["低饱和", "灰调", "柔和", "淡雅", "克制", "雾感"],
        "高饱和": ["高饱和", "鲜艳", "浓郁", "强烈", "活力"],
        "暗调": ["暗调", "低调", "夜景", "压暗", "深色"],
        "明亮": ["明亮", "高调", "明快", "亮堂", "自然光"],
    },
    "brightness": {
        "偏暗": ["暗调", "低调", "夜景", "压暗", "深色"],
        "偏亮": ["明亮", "高调", "通透", "清新", "自然光", "干净"],
    },
    "contrast": {
        "低": ["低对比", "柔光", "柔和", "空气感", "朦胧", "自然"],
        "高": ["高对比", "硬光", "强阴影", "戏剧感", "大片", "商业"],
    },
    "atmosphere": {
        "干净": ["干净", "极简", "清爽", "通透"],
        "自然": ["自然", "自然光", "生活感", "真实"],
        "梦幻": ["梦幻", "柔焦", "朦胧", "空气感"],
        "商业": ["商业", "广告", "高级", "质感", "大片"],
        "复古": ["复古", "胶片", "怀旧", "颗粒"],
        "冷静": ["冷静", "清冷", "蓝调", "冷色"],
    },
    "texture": {
        "柔和": ["柔和", "柔焦", "雾感", "奶油", "梦幻"],
        "强化": ["质感", "锐利", "清晰", "细节", "硬朗"],
    },
    "clarity": {
        "低": ["柔光", "柔焦", "空气感", "朦胧", "梦幻"],
        "高": ["清晰", "锐利", "硬朗", "高对比", "质感"],
    },
    "dehaze": {
        "无": ["干净", "通透", "清爽"],
        "轻微": ["空气感", "雾感", "柔和"],
        "明显": ["去雾", "强对比", "大片", "戏剧感"],
    },
    "light": {
        "自然光": ["自然光", "窗光", "户外", "日光"],
        "柔光": ["柔光", "漫射光", "阴天", "柔和"],
        "硬光": ["硬光", "强阴影", "直射光", "戏剧感"],
        "电影感光线": ["电影感", "侧逆光", "轮廓光", "大片"],
    },
}


def get_input_mode(has_image, has_text):
    if has_image and has_text:
        return "模式 C：图片 + 文字组合模式"
    if has_image:
        return "模式 A：参考图片模式"
    if has_text:
        return "模式 B：文字描述模式"
    return None


def pick_by_threshold(value, low_limit, high_limit, low_label, middle_label, high_label):
    if value < low_limit:
        return low_label
    if value > high_limit:
        return high_label
    return middle_label


def format_rgb(rgb):
    return f"RGB({rgb[0]}, {rgb[1]}, {rgb[2]})"


def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(rgb[0], rgb[1], rgb[2])


def format_percent(value):
    return f"{value * 100:.1f}%"


def get_luminance(rgb):
    red, green, blue = rgb
    return 0.299 * red + 0.587 * green + 0.114 * blue


def classify_color_temperature(rgb):
    red, _, blue = rgb
    if red - blue > 18:
        return "暖色"
    if blue - red > 18:
        return "冷色"
    return "中性"


def describe_color(rgb):
    red, green, blue = [value / 255 for value in rgb]
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    hue_degrees = hue * 360
    luminance = get_luminance(rgb)
    temperature = classify_color_temperature(rgb)

    if saturation < 0.14:
        if luminance > 220:
            return "暖白" if temperature == "暖色" else "冷白" if temperature == "冷色" else "柔白"
        if luminance > 150:
            return "低饱和暖灰" if temperature == "暖色" else "低饱和冷灰" if temperature == "冷色" else "低饱和浅灰"
        if luminance > 75:
            return "中性灰" if temperature == "中性" else f"低饱和{temperature[:1]}灰"
        return "深灰黑"

    if 20 <= hue_degrees < 50 and luminance < 120:
        base_name = "暗棕"
    elif hue_degrees < 20 or hue_degrees >= 340:
        base_name = "红色"
    elif hue_degrees < 50:
        base_name = "橙色"
    elif hue_degrees < 75:
        base_name = "黄色"
    elif hue_degrees < 155:
        base_name = "绿色"
    elif hue_degrees < 200:
        base_name = "青色"
    elif hue_degrees < 255:
        base_name = "蓝色"
    elif hue_degrees < 290:
        base_name = "紫色"
    else:
        base_name = "洋红"

    saturation_prefix = "低饱和" if saturation < 0.35 else "高饱和" if saturation > 0.68 else ""
    brightness_prefix = "暗" if luminance < 80 and "暗" not in base_name else "明亮" if luminance > 185 else ""

    if base_name in ["蓝色", "青色", "绿色"] and saturation < 0.45:
        return f"{brightness_prefix}低饱和冷{base_name}".strip()
    if base_name in ["橙色", "黄色", "暗棕"] and saturation < 0.45:
        return f"{brightness_prefix}低饱和暖{base_name}".strip()

    return f"{brightness_prefix}{saturation_prefix}{base_name}".strip()


def estimate_style_from_pixels(pixels, average_rgb):
    pixels_float = pixels.astype(float)
    luminance = (
        0.299 * pixels_float[:, :, 0]
        + 0.587 * pixels_float[:, :, 1]
        + 0.114 * pixels_float[:, :, 2]
    )
    average_brightness = float(luminance.mean())
    contrast_value = float(luminance.std())

    max_channel = pixels_float.max(axis=2)
    min_channel = pixels_float.min(axis=2)
    saturation_map = (max_channel - min_channel) / np.maximum(max_channel, 1)
    saturation_value = float(saturation_map.mean())

    red, green, blue = average_rgb
    warm_cool_gap = red - blue
    green_magenta_gap = green - ((red + blue) / 2)

    temperature = "中性"
    if warm_cool_gap > 12:
        temperature = "偏暖"
    elif warm_cool_gap < -12:
        temperature = "偏冷"

    tint = "中性"
    if green_magenta_gap > 10:
        tint = "偏绿"
    elif green_magenta_gap < -10:
        tint = "偏洋红"

    exposure = pick_by_threshold(average_brightness, 95, 170, "偏暗", "正常", "偏亮")
    contrast = pick_by_threshold(contrast_value, 38, 68, "低", "中", "高")
    saturation = pick_by_threshold(saturation_value, 0.22, 0.46, "低", "中", "高")
    vibrance = "高" if saturation == "高" else "中" if saturation == "中" else "低"

    dark_ratio = float((luminance < 85).mean())
    midtone_ratio = float(((luminance >= 85) & (luminance <= 180)).mean())
    highlight_ratio = float((luminance > 180).mean())
    highlight_overflow_ratio = float((luminance > 245).mean())
    black_crush_ratio = float((luminance < 12).mean())

    highlights = "压低" if highlight_ratio > 0.34 or highlight_overflow_ratio > 0.01 else "建议保留"
    if highlight_ratio < 0.12 and exposure == "偏暗":
        highlights = "提亮"

    shadows = "抬起" if dark_ratio > 0.36 or black_crush_ratio > 0.01 else "保留"
    if contrast == "高" and exposure != "偏暗":
        shadows = "建议压暗"

    whites = "明亮" if highlight_ratio > 0.28 else "柔和" if highlight_ratio < 0.12 else "正常"
    blacks = "深黑" if dark_ratio > 0.34 else "浅黑" if dark_ratio < 0.12 else "正常"

    texture = "柔和" if contrast == "低" and saturation != "高" else "强化" if contrast == "高" else "自然"
    clarity = contrast
    dehaze = "明显" if contrast == "高" and saturation != "低" else "轻微" if contrast == "中" else "无"

    light_feel = "柔和自然光"
    if contrast == "高":
        light_feel = "方向感更强的硬光或电影感侧光"
    elif exposure == "偏亮":
        light_feel = "明亮通透的自然光"
    elif exposure == "偏暗":
        light_feel = "低照度、保留暗部氛围的光线"

    color_direction = "保持自然 RGB 平衡"
    if temperature == "偏冷":
        color_direction = "蓝青冷色方向"
    elif temperature == "偏暖":
        color_direction = "暖黄橙色方向"

    return {
        "temperature": temperature,
        "tint": tint,
        "exposure": exposure,
        "contrast": contrast,
        "highlights": highlights,
        "shadows": shadows,
        "whites": whites,
        "blacks": blacks,
        "texture": texture,
        "clarity": clarity,
        "dehaze": dehaze,
        "vibrance": vibrance,
        "saturation": saturation,
        "light_feel": light_feel,
        "color_direction": color_direction,
        "average_brightness": round(average_brightness, 1),
        "contrast_value": round(contrast_value, 1),
        "saturation_value": round(saturation_value, 3),
        "histogram": {
            "dark_ratio": dark_ratio,
            "midtone_ratio": midtone_ratio,
            "highlight_ratio": highlight_ratio,
            "highlight_overflow_ratio": highlight_overflow_ratio,
            "black_crush_ratio": black_crush_ratio,
        },
    }


def extract_dominant_colors(pixels, color_count=5, sample_size=20000):
    flat_pixels = pixels.reshape(-1, 3)
    rng = np.random.default_rng(42)

    if len(flat_pixels) > sample_size:
        sample_indices = rng.choice(len(flat_pixels), size=sample_size, replace=False)
        sampled_pixels = flat_pixels[sample_indices]
    else:
        sampled_pixels = flat_pixels

    unique_pixels = np.unique(sampled_pixels, axis=0)
    cluster_count = min(color_count, len(unique_pixels))
    if cluster_count == 0:
        return []

    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = kmeans.fit_predict(sampled_pixels)
    centers = np.clip(np.rint(kmeans.cluster_centers_), 0, 255).astype(int)
    counts = np.bincount(labels, minlength=cluster_count)
    order = np.argsort(counts)[::-1]

    colors = []
    for index in order:
        rgb = tuple(int(value) for value in centers[index])
        proportion = float(counts[index] / counts.sum())
        colors.append(
            {
                "rgb": rgb,
                "hex": rgb_to_hex(rgb),
                "proportion": proportion,
                "description": describe_color(rgb),
                "temperature_family": classify_color_temperature(rgb),
            }
        )

    return colors


def analyze_color_structure(dominant_colors, style_estimate):
    if not dominant_colors:
        return "未能提取到足够的主色信息。"

    top_color = dominant_colors[0]
    second_color = dominant_colors[1] if len(dominant_colors) > 1 else None
    top_ratio = top_color["proportion"]
    cold_ratio = sum(color["proportion"] for color in dominant_colors if color["temperature_family"] == "冷色")
    warm_ratio = sum(color["proportion"] for color in dominant_colors if color["temperature_family"] == "暖色")

    if cold_ratio > warm_ratio + 0.12:
        temperature_text = "整体更偏冷色"
    elif warm_ratio > cold_ratio + 0.12:
        temperature_text = "整体更偏暖色"
    else:
        temperature_text = "冷暖关系相对平衡"

    if top_ratio > 0.45:
        concentration_text = "主色集中度较高，画面风格统一。"
    elif top_ratio < 0.28:
        concentration_text = "主色较分散，画面颜色层次更复杂。"
    else:
        concentration_text = "主色占比适中，画面有统一方向，也保留一定层次。"

    second_text = ""
    if second_color:
        second_text = (
            f"辅色为 {second_color['description']} {second_color['hex']}，"
            f"约占 {format_percent(second_color['proportion'])}。"
        )

    return (
        f"画面以 {top_color['description']} {top_color['hex']} 为主，"
        f"约占 {format_percent(top_color['proportion'])}。"
        f"{second_text}"
        f"{temperature_text}，饱和度倾向为{style_estimate['saturation']}。"
        f"{concentration_text}"
    )


def analyze_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    pixels = np.array(image)
    average_rgb_float = pixels.mean(axis=(0, 1))
    average_rgb = tuple(int(round(value)) for value in average_rgb_float)
    style_estimate = estimate_style_from_pixels(pixels, average_rgb)
    dominant_colors = extract_dominant_colors(pixels)
    color_structure = analyze_color_structure(dominant_colors, style_estimate)

    return {
        "image": image,
        "width": image.width,
        "height": image.height,
        "average_rgb": average_rgb,
        "style_estimate": style_estimate,
        "dominant_colors": dominant_colors,
        "color_structure": color_structure,
    }


def find_keyword_matches(text, rules):
    matched = {}
    text_lower = text.lower()

    for category, options in rules.items():
        matched[category] = {}
        for label, keywords in options.items():
            hits = [keyword for keyword in keywords if keyword.lower() in text_lower]
            if hits:
                matched[category][label] = hits

    return matched


def first_matched_label(matches, category, default):
    labels = list(matches[category].keys())
    return labels[0] if labels else default


def build_suggested_palette(text_analysis):
    temperature = text_analysis["color_temperature"]
    tone = text_analysis["tone"]

    if temperature == "偏冷":
        palette = [
            ((124, 151, 165), "#7C97A5", "低饱和冷灰蓝", "建议主色"),
            ((214, 226, 226), "#D6E2E2", "冷白高光", "建议高光色"),
            ((84, 112, 116), "#547074", "青灰阴影", "建议阴影色"),
            ((176, 190, 180), "#B0BEB4", "低饱和灰绿", "建议辅助色"),
            ((40, 52, 58), "#28343A", "深蓝灰黑", "建议黑位"),
        ]
    elif temperature == "偏暖":
        palette = [
            ((190, 150, 104), "#BE9668", "暖棕米色", "建议主色"),
            ((235, 222, 198), "#EBDEC6", "暖米白", "建议高光色"),
            ((132, 87, 56), "#845738", "暗棕", "建议阴影色"),
            ((216, 177, 115), "#D8B173", "柔和金橙", "建议辅助色"),
            ((54, 40, 32), "#362820", "暖深黑", "建议黑位"),
        ]
    else:
        palette = [
            ((155, 158, 154), "#9B9E9A", "中性灰", "建议主色"),
            ((230, 228, 220), "#E6E4DC", "柔白", "建议高光色"),
            ((92, 96, 94), "#5C605E", "深灰", "建议阴影色"),
            ((174, 162, 142), "#AEA28E", "低饱和米灰", "建议辅助色"),
            ((38, 40, 40), "#262828", "中性深黑", "建议黑位"),
        ]

    if "高饱和" in tone:
        palette[0] = ((78, 141, 210), "#4E8DD2", "高饱和蓝色", "建议主色")
        palette[3] = ((232, 151, 62), "#E8973E", "高饱和橙色", "建议辅助色")
    elif "低饱和" in tone:
        palette = [
            (rgb, hex_value, f"低饱和{description}" if "低饱和" not in description else description, role)
            for rgb, hex_value, description, role in palette
        ]

    return [
        {
            "rgb": rgb,
            "hex": hex_value,
            "description": description,
            "role": role,
            "temperature_family": classify_color_temperature(rgb),
        }
        for rgb, hex_value, description, role in palette
    ]


def infer_text_style(text):
    matches = find_keyword_matches(text, KEYWORD_RULES)

    cold_hits = matches["color_temperature"].get("偏冷", [])
    warm_hits = matches["color_temperature"].get("偏暖", [])
    if cold_hits and warm_hits:
        color_temperature = "混合"
    elif cold_hits:
        color_temperature = "偏冷"
    elif warm_hits:
        color_temperature = "偏暖"
    else:
        color_temperature = "中性"

    tint = "中性"
    if matches["tint"].get("偏绿") and matches["tint"].get("偏洋红"):
        tint = "中性"
    elif matches["tint"].get("偏绿"):
        tint = "偏绿"
    elif matches["tint"].get("偏洋红"):
        tint = "偏洋红"

    tone_hits = list(matches["tone"].keys())
    tone = " / ".join(tone_hits) if tone_hits else "中性"

    if matches["brightness"].get("偏暗"):
        brightness = "偏暗"
    elif matches["brightness"].get("偏亮"):
        brightness = "偏亮"
    else:
        brightness = "中等"

    if matches["contrast"].get("低") and matches["contrast"].get("高"):
        contrast = "中"
    elif matches["contrast"].get("低"):
        contrast = "低"
    elif matches["contrast"].get("高"):
        contrast = "高"
    else:
        contrast = "中"

    atmosphere = list(matches["atmosphere"].keys()) or ["自然"]
    texture = first_matched_label(matches, "texture", "自然")
    clarity = first_matched_label(matches, "clarity", "中")
    dehaze = first_matched_label(matches, "dehaze", "轻微" if "电影感" in tone else "无")
    light_feel = first_matched_label(matches, "light", "自然光")

    saturation = "低" if "低饱和" in tone else "高" if "高饱和" in tone else "中"
    vibrance = "低" if saturation == "低" else "高" if saturation == "高" else "中"

    exposure = "偏暗" if brightness == "偏暗" else "偏亮" if brightness == "偏亮" else "正常"
    highlights = "压低" if exposure == "偏亮" or "电影感" in tone else "建议保留"
    shadows = "抬起" if "清新" in tone or "空气感" in text else "建议压暗" if "暗调" in tone else "保留"
    whites = "明亮" if exposure == "偏亮" else "柔和" if "低饱和" in tone or "柔和" in texture else "正常"
    blacks = "深黑" if exposure == "偏暗" or contrast == "高" else "浅黑" if contrast == "低" else "正常"

    color_direction = "自然中性色彩"
    if color_temperature == "偏冷":
        color_direction = "蓝青、青灰、低饱和冷色方向"
    elif color_temperature == "偏暖":
        color_direction = "暖黄、橙金、柔和暖色方向"
    elif color_temperature == "混合":
        color_direction = "冷暖混合，保留局部暖光与冷色环境"

    style_estimate = {
        "temperature": color_temperature,
        "tint": tint,
        "exposure": exposure,
        "contrast": contrast,
        "highlights": highlights,
        "shadows": shadows,
        "whites": whites,
        "blacks": blacks,
        "texture": texture,
        "clarity": clarity,
        "dehaze": dehaze,
        "vibrance": vibrance,
        "saturation": saturation,
        "light_feel": light_feel,
        "color_direction": color_direction,
    }

    suggested_palette = build_suggested_palette(
        {
            "color_temperature": color_temperature,
            "tone": tone,
        }
    )

    return {
        "matches": matches,
        "color_temperature": color_temperature,
        "tint": tint,
        "tone": tone,
        "brightness": brightness,
        "contrast": contrast,
        "atmosphere": atmosphere,
        "style_estimate": style_estimate,
        "suggested_palette": suggested_palette,
    }


def build_style_lines(style_estimate):
    return [
        f"白平衡 / 色彩基础：Temperature {style_estimate['temperature']}，Tint {style_estimate['tint']}",
        f"基础明暗：Exposure {style_estimate['exposure']}，Contrast {style_estimate['contrast']}",
        (
            "高光与阴影层次："
            f"Highlights {style_estimate['highlights']}，Shadows {style_estimate['shadows']}，"
            f"Whites {style_estimate['whites']}，Blacks {style_estimate['blacks']}"
        ),
        (
            "质感控制："
            f"Texture {style_estimate['texture']}，Clarity {style_estimate['clarity']}，"
            f"Dehaze {style_estimate['dehaze']}"
        ),
        f"色彩强度：Vibrance {style_estimate['vibrance']}，Saturation {style_estimate['saturation']}",
        f"光线感觉：{style_estimate['light_feel']}",
        f"颜色方向：{style_estimate['color_direction']}",
    ]


def build_histogram_description(histogram):
    return (
        f"暗部占比趋势：{format_percent(histogram['dark_ratio'])}\n"
        f"中间调占比趋势：{format_percent(histogram['midtone_ratio'])}\n"
        f"高光占比趋势：{format_percent(histogram['highlight_ratio'])}\n"
        f"高光溢出风险：{'有' if histogram['highlight_overflow_ratio'] > 0.01 else '低'} "
        f"({format_percent(histogram['highlight_overflow_ratio'])})\n"
        f"黑位压死风险：{'有' if histogram['black_crush_ratio'] > 0.01 else '低'} "
        f"({format_percent(histogram['black_crush_ratio'])})"
    )


def get_target_style(image_analysis=None, text_analysis=None):
    if text_analysis:
        return text_analysis["style_estimate"]
    if image_analysis:
        return image_analysis["style_estimate"]
    return None


def format_palette_for_prompt(dominant_colors):
    if not dominant_colors:
        return "未提供真实主色结构。"

    color_parts = []
    for color in dominant_colors:
        color_parts.append(
            f"{color['description']} {color['hex']} {format_rgb(color['rgb'])} 约 {format_percent(color['proportion'])}"
        )
    return "；".join(color_parts)


def format_suggested_palette_for_prompt(suggested_palette):
    color_parts = []
    for color in suggested_palette:
        color_parts.append(
            f"{color['role']}：{color['description']} {color['hex']} {format_rgb(color['rgb'])}"
        )
    return "；".join(color_parts)


def build_style_analysis(mode, image_analysis=None, text_analysis=None, user_text=""):
    lines = [
        f"当前使用{mode}。",
        "以下为基于像素或文字关键词的方向性估算，不等同于精确修图软件滑块数值。",
    ]

    if image_analysis:
        image_style = image_analysis["style_estimate"]
        lines.append(
            "图片像素分析：画面尺寸为 "
            f"{image_analysis['width']} x {image_analysis['height']}，"
            f"平均颜色为 {format_rgb(image_analysis['average_rgb'])}，"
            f"平均亮度约 {image_style['average_brightness']}，"
            f"亮度标准差约 {image_style['contrast_value']}，"
            f"平均饱和度估算约 {image_style['saturation_value']}。"
        )
        lines.append(f"颜色结构：{image_analysis['color_structure']}")

    if text_analysis:
        lines.append(
            "文字关键词推断：目标色温为"
            f"{text_analysis['color_temperature']}，Tint {text_analysis['tint']}，"
            f"色调倾向为{text_analysis['tone']}，"
            f"明度{text_analysis['brightness']}，对比{text_analysis['contrast']}，"
            f"氛围关键词为{'、'.join(text_analysis['atmosphere'])}。"
        )

    target = get_target_style(image_analysis, text_analysis)
    if target:
        lines.append("风格方向：")
        lines.extend(build_style_lines(target))

    if image_analysis and text_analysis:
        lines.append(
            "综合理解：图片分析提供原始客观基础，文字描述提供目标风格方向。"
            "如果二者冲突，最终调色应保留图片主体、构图、基础光影和参考图色彩结构，"
            "同时向文字描述的目标色调与氛围调整。"
        )
    elif image_analysis:
        lines.append("综合理解：以参考图的像素信息和真实主色结构作为主要风格依据。")
    elif text_analysis:
        lines.append(
            "综合理解：这是根据文字关键词生成的推断型风格建议，"
            "不包含真实 RGB、直方图或颜色占比。"
        )

    if user_text:
        lines.append(f"用户描述：{user_text}")

    return "\n".join(lines)


def build_prompt(mode, image_analysis=None, text_analysis=None, user_text=""):
    target = get_target_style(image_analysis, text_analysis)
    if target is None:
        return ""

    atmosphere = "自然"
    if text_analysis:
        atmosphere = "、".join(text_analysis["atmosphere"])
    elif image_analysis:
        atmosphere = "基于参考图的真实色彩与光影氛围"

    image_base = ""
    color_structure_prompt = ""
    if image_analysis:
        image_base = (
            f"参考图片尺寸为 {image_analysis['width']} x {image_analysis['height']}，"
            f"平均色彩为 {format_rgb(image_analysis['average_rgb'])}。"
        )
        color_structure_prompt = (
            "参考图真实主色结构："
            f"{format_palette_for_prompt(image_analysis['dominant_colors'])}。"
            f"颜色结构说明：{image_analysis['color_structure']}"
        )

    text_target = f"目标文字方向为“{user_text}”。" if user_text else ""
    text_palette_prompt = ""
    if text_analysis and not image_analysis:
        text_palette_prompt = (
            "推断型建议色板，不是真实像素提取："
            f"{format_suggested_palette_for_prompt(text_analysis['suggested_palette'])}。"
        )

    if image_analysis and text_analysis:
        opening = (
            "以参考图片为原始基础，保留原图主体、构图、透视关系、主要明暗结构、真实纹理和色彩比例；"
            "同时根据文字描述进行目标风格调整。"
            "如果参考图主色与文字目标发生冲突，在保留参考图色彩结构的基础上，向文字描述的目标色调调整。"
        )
    elif image_analysis:
        opening = "以参考图片为主要视觉依据，保持原图主体、构图、光线方向、空间关系和整体色彩结构。"
    else:
        opening = "根据文字描述建立完整摄影调色方向，用于 image2 图像编辑或图像生成工作流。"

    return (
        f"{opening}\n\n"
        f"{image_base}{text_target}\n"
        f"{color_structure_prompt}{text_palette_prompt}\n\n"
        "整体视觉氛围："
        f"画面应呈现{atmosphere}的气质，保持摄影感、真实光线和统一的调色逻辑，"
        "不要让风格变成简单滤镜，而要像修图软件精细处理调整后的成片。\n\n"
        "色彩方向与比例："
        f"整体颜色向{target['color_direction']}调整；"
        f"饱和度方向为{target['saturation']}，鲜艳度方向为{target['vibrance']}。"
        "如果有参考图，请根据主色 HEX、RGB 和占比关系调整目标图片的色彩比例，"
        "让主色、辅色、高光色、阴影色之间保持清晰层次和统一视觉气质。\n\n"
        "白平衡与色调："
        f"Temperature 为{target['temperature']}，Tint 为{target['tint']}，"
        "颜色过渡要自然，肤色或主体颜色不要出现不合理偏移。\n\n"
        "明度与对比："
        f"Exposure 建议{target['exposure']}，Contrast 建议{target['contrast']}；"
        "保持主体清楚可读，让背景和主体之间有稳定的层次关系。\n\n"
        "高光、阴影、白位、黑位："
        f"Highlights {target['highlights']}，避免高光区域刺眼或丢失细节；"
        f"Shadows {target['shadows']}，保留暗部体积和空间感；"
        f"Whites {target['whites']}，Blacks {target['blacks']}，"
        "让画面既有层次又不过度发灰。\n\n"
        "质感控制："
        f"Texture {target['texture']}，Clarity {target['clarity']}，Dehaze {target['dehaze']}；"
        "细节应自然、有真实摄影质感，避免过度锐化、过度磨皮或塑料感。\n\n"
        "光线感觉与画面质感："
        f"使用{target['light_feel']}，保留自然阴影、真实反差、细腻纹理和干净背景，"
        "让画面适合高质量摄影修图、商业视觉或 image2 编辑输出。\n\n"
        "需要保留：原始主体身份、构图、关键物体位置、空间关系、真实材质、主要光线方向。"
        "如有参考图，还要保留参考图的主色比例关系和整体视觉气质。\n"
        "需要避免：过曝、欠曝、严重偏色、主体变形、背景杂乱、低清晰度、色彩断层、脏灰色调和不自然 AI 痕迹。"
    )


def build_negative_prompt():
    return (
        "过曝, 欠曝, 高光死白, 黑位压死, 严重偏色, 脏灰色调, 色彩断层, "
        "过度锐化, 过度磨皮, 塑料质感, 不自然肤色, 主体变形, 五官变形, "
        "背景杂乱, 噪点过多, 低清晰度, 低质感, 过度 HDR, 风格不统一, "
        "不真实光线, 不合理阴影, AI 痕迹明显"
    )


def build_image_report_lines(image_analysis):
    if not image_analysis:
        return []

    image_style = image_analysis["style_estimate"]
    return [
        f"- 图片宽高：{image_analysis['width']} x {image_analysis['height']}",
        f"- 平均 RGB：{format_rgb(image_analysis['average_rgb'])}",
        f"- 平均亮度估算：{image_style['average_brightness']}",
        f"- 亮度标准差估算：{image_style['contrast_value']}",
        f"- 平均饱和度估算：{image_style['saturation_value']}",
    ]


def build_text_report_lines(text_analysis):
    if not text_analysis:
        return []

    return [
        f"- 色温：{text_analysis['color_temperature']}",
        f"- Tint：{text_analysis['tint']}",
        f"- 色调：{text_analysis['tone']}",
        f"- 明度倾向：{text_analysis['brightness']}",
        f"- 对比倾向：{text_analysis['contrast']}",
        f"- 氛围关键词：{'、'.join(text_analysis['atmosphere'])}",
        "- 说明：文字模式属于推断型分析，不包含真实 RGB、直方图或颜色占比。",
    ]


def build_palette_report_lines(image_analysis=None, text_analysis=None):
    lines = []

    if image_analysis:
        lines.append("### 主色 / 色卡")
        lines.append("主色来自本地像素采样与 KMeans 聚类，比例为近似估算。")
        for color in image_analysis["dominant_colors"]:
            lines.append(
                f"- {color['description']}：{color['hex']}，"
                f"{format_rgb(color['rgb'])}，占比 {format_percent(color['proportion'])}"
            )
        lines.append("")
        lines.append("### 颜色结构说明")
        lines.append(image_analysis["color_structure"])
    elif text_analysis:
        lines.append("### 推断型建议色板")
        lines.append("这是根据文字关键词生成的建议色板，不是真实像素提取，也不代表真实颜色占比。")
        for color in text_analysis["suggested_palette"]:
            lines.append(
                f"- {color['role']}：{color['description']}，"
                f"{color['hex']}，{format_rgb(color['rgb'])}"
            )

    return lines


def build_full_report(
    mode,
    image_analysis,
    text_analysis,
    target_style,
    style_analysis,
    final_prompt,
    negative_prompt,
):
    lines = [
        "# 视觉风格分析报告",
        "",
        "以下为基于像素或文字关键词的方向性估算，不等同于精确修图软件滑块数值。",
        "",
        "## 当前模式",
        mode,
        "",
    ]

    if image_analysis:
        lines.extend(["## 图片分析结果", *build_image_report_lines(image_analysis), ""])

    if text_analysis:
        lines.extend(["## 文字推断结果", *build_text_report_lines(text_analysis), ""])

    palette_lines = build_palette_report_lines(image_analysis, text_analysis)
    if palette_lines:
        lines.extend(["## 主色 / 建议色板", *palette_lines, ""])

    if target_style:
        lines.extend(["## 风格估算建议"])
        lines.extend(f"- {line}" for line in build_style_lines(target_style))
        lines.append("")

    if image_analysis:
        lines.extend(
            [
                "## 直方图 / 吨调趋势",
                build_histogram_description(image_analysis["style_estimate"]["histogram"]),
                "",
            ]
        )

    lines.extend(
        [
            "## 中文风格分析",
            style_analysis,
            "",
            "## 最终详细提示词",
            final_prompt,
            "",
            "## Negative prompt / 避免项",
            negative_prompt,
            "",
        ]
    )

    return "\n".join(lines)


def show_keyword_matches(matches):
    has_any_match = False

    for category, options in matches.items():
        for label, keywords in options.items():
            has_any_match = True
            st.write(f"- {category} / {label}：{', '.join(keywords)}")

    if not has_any_match:
        st.write("未命中明显关键词，使用中性默认推断。")


def show_style_suggestions(style_estimate):
    for line in build_style_lines(style_estimate):
        st.write(f"- {line}")


def show_color_swatch(color, show_proportion=True):
    swatch_column, text_column = st.columns([1, 4])
    with swatch_column:
        st.markdown(
            f"""
            <div style="
                width: 72px;
                height: 72px;
                border-radius: 8px;
                border: 1px solid rgba(0, 0, 0, 0.18);
                background: {color['hex']};
            "></div>
            """,
            unsafe_allow_html=True,
        )
    with text_column:
        st.write(f"**{color['description']}**")
        st.write(f"{color['hex']} | {format_rgb(color['rgb'])}")
        if show_proportion:
            st.write(f"占比：{format_percent(color['proportion'])}")
        else:
            st.write(color["role"])


def show_color_palette(colors, show_proportion=True):
    for color in colors:
        show_color_swatch(color, show_proportion=show_proportion)


st.title("视觉风格提示词实验室 / Visual Style Prompt Lab")
st.write("上传参考图或输入文字描述，生成风格分析和提示词。")
st.caption("以下为基于像素或文字关键词的方向性估算，不等同于精确修图软件滑块数值。")

uploaded_file = st.file_uploader(
    "上传参考图片",
    type=["jpg", "jpeg", "png", "webp"],
)

text_description = st.text_area(
    "输入文字风格描述",
    placeholder="例如：日式清新冷色调，海边健身房，自然光，空气感强，画面干净",
    height=120,
)

generate_button = st.button("生成分析", type="primary")

if generate_button:
    has_image = uploaded_file is not None
    cleaned_text = text_description.strip()
    has_text = bool(cleaned_text)
    mode = get_input_mode(has_image, has_text)

    if mode is None:
        st.warning("请至少上传一张参考图片，或输入一段文字描述。")
    else:
        image_analysis = analyze_image(uploaded_file) if has_image else None
        text_analysis = infer_text_style(cleaned_text) if has_text else None
        target_style = get_target_style(image_analysis, text_analysis)

        st.divider()
        st.subheader("当前模式")
        st.info(mode)

        if image_analysis:
            st.subheader("图片基础分析结果")
            st.image(image_analysis["image"], caption="参考图片预览", use_container_width=True)
            st.write(f"图片宽高：{image_analysis['width']} x {image_analysis['height']}")
            st.write(f"平均 RGB：{format_rgb(image_analysis['average_rgb'])}")
            st.write(f"平均亮度估算：{image_analysis['style_estimate']['average_brightness']}")
            st.write(f"亮度标准差估算：{image_analysis['style_estimate']['contrast_value']}")
            st.write(f"平均饱和度估算：{image_analysis['style_estimate']['saturation_value']}")

            st.subheader("主色提取与色卡")
            st.caption("主色来自本地像素采样与 KMeans 聚类，比例为近似估算。")
            show_color_palette(image_analysis["dominant_colors"], show_proportion=True)

            st.subheader("颜色结构说明")
            st.write(image_analysis["color_structure"])

        if text_analysis:
            st.subheader("文字推断结果")
            st.caption("文字模式属于推断型分析，不包含真实 RGB、直方图或颜色占比。")
            st.write(f"色温：{text_analysis['color_temperature']}")
            st.write(f"Tint：{text_analysis['tint']}")
            st.write(f"色调：{text_analysis['tone']}")
            st.write(f"明度倾向：{text_analysis['brightness']}")
            st.write(f"对比倾向：{text_analysis['contrast']}")
            st.write(f"氛围关键词：{'、'.join(text_analysis['atmosphere'])}")

            with st.expander("查看命中的关键词"):
                show_keyword_matches(text_analysis["matches"])

            if not image_analysis:
                st.subheader("推断型建议色板")
                st.caption("这是根据文字关键词生成的建议色板，不是真实像素提取，也不代表真实颜色占比。")
                show_color_palette(text_analysis["suggested_palette"], show_proportion=False)

        if target_style:
            st.subheader("风格估算建议")
            st.caption("以下为方向性估算，不等同于精确修图软件滑块数值。")
            if image_analysis and text_analysis:
                st.write("组合模式中，下方建议以文字描述作为目标方向，图片分析作为原始参考基础。")
            show_style_suggestions(target_style)

        if image_analysis:
            st.subheader("直方图 / 吨调趋势说明")
            st.text(build_histogram_description(image_analysis["style_estimate"]["histogram"]))

        style_analysis = build_style_analysis(
            mode,
            image_analysis=image_analysis,
            text_analysis=text_analysis,
            user_text=cleaned_text,
        )
        final_prompt = build_prompt(
            mode,
            image_analysis=image_analysis,
            text_analysis=text_analysis,
            user_text=cleaned_text,
        )
        negative_prompt = build_negative_prompt()
        report_markdown = build_full_report(
            mode,
            image_analysis,
            text_analysis,
            target_style,
            style_analysis,
            final_prompt,
            negative_prompt,
        )

        st.subheader("生成的中文风格分析")
        st.text_area("分析结果", value=style_analysis, height=340)

        st.subheader("最终详细提示词")
        st.text_area("可复制 prompt", value=final_prompt, height=480)
        with st.expander("复制友好版 prompt"):
            st.caption("展开后可使用代码块右上角的复制按钮，或直接选中文本复制。")
            st.code(final_prompt, language="text")

        st.subheader("Negative prompt / 避免项")
        st.text_area("可复制 negative prompt", value=negative_prompt, height=160)

        st.subheader("导出分析报告")
        st.caption("报告只包含当前页面的文本分析结果，不包含原始图片文件。")
        download_column_md, download_column_txt = st.columns(2)
        with download_column_md:
            st.download_button(
                "下载 Markdown 报告",
                data=report_markdown,
                file_name="visual_style_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with download_column_txt:
            st.download_button(
                "下载 TXT 报告",
                data=report_markdown,
                file_name="visual_style_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
