import colorsys
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.cluster import KMeans


st.set_page_config(
    page_title="视觉风格提示词实验室",
    page_icon="🎨",
    layout="centered",
)

PROJECT_ROOT = Path(__file__).parent
TEMPLATE_ASSETS_DIR = PROJECT_ROOT / "assets" / "templates"
DONATE_ASSETS_DIR = PROJECT_ROOT / "assets" / "donate"
PINTEREST_SEARCH_BASE_URL = "https://www.pinterest.com/search/pins/?q="
GOOGLE_IMAGES_SEARCH_BASE_URL = "https://www.google.com/search?tbm=isch&q="
BING_IMAGES_SEARCH_BASE_URL = "https://www.bing.com/images/search?q="
FALLBACK_TEMPLATE_PALETTE = ["#F2F2F2", "#C9C9C9", "#8A8A8A", "#3A3A3A", "#111111"]
ACTIVE_MODE_LABELS = {
    "image_only": "图片模式",
    "text_only": "文字灵感搜索辅助模式",
    "text_search_image": "文字灵感 + 参考图分析模式",
    "image_text": "图片 + 文字模式",
    "template_only": "模板模式",
}

SEARCH_TRANSLATIONS = {
    "蒸汽波": "vaporwave",
    "废土": "wasteland",
    "赛博": "cyberpunk",
    "寺庙": "temple",
    "猫": "cat",
    "婚礼": "wedding",
    "贵州": "Guizhou",
    "苗寨": "Miao village",
    "雨后": "after rain",
    "海边": "beach",
    "大海": "ocean",
    "森林": "forest",
    "星空": "starry sky",
    "简约": "minimal",
    "极简": "minimalist",
    "健身房": "gym",
    "山寨": "mountain village",
    "村寨": "village",
    "霓虹": "neon",
    "电影感": "cinematic",
    "纪实": "documentary",
    "复古": "vintage",
    "胶片": "film",
    "寺院": "temple",
    "古镇": "old town",
    "婚纱": "bridal",
}

EXACT_SEARCH_QUERY_MAP = {
    "蒸汽波猫": "vaporwave cat aesthetic color palette",
    "废土婚礼": "wasteland wedding cinematic photography color palette",
    "赛博寺庙": "cyberpunk temple neon atmosphere color palette",
    "贵州雨后苗寨": "Guizhou Miao village after rain documentary photography color palette",
}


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


TEXT_SCENE_PRESETS = [
    {
        "label": "大海 / 海边",
        "keywords": ["大海", "海边", "海滩", "海岸", "海岛", "沙滩", "海水", "浪花", "棕榈", "beach", "ocean", "sea"],
        "color_temperature": "偏冷或冷暖混合",
        "tint": "中性偏青",
        "tone": "青蓝、海水蓝、沙滩米白",
        "brightness": "偏亮",
        "contrast": "中",
        "saturation": "中到偏高",
        "vibrance": "中到高",
        "exposure": "偏亮",
        "texture": "自然",
        "clarity": "中",
        "dehaze": "无",
        "light_feel": "清透自然光",
        "atmosphere": ["清透", "开阔", "自然光", "空气感", "度假感"],
        "color_direction": "海水青蓝、浅沙色、浪花白、深海蓝与棕榈绿的清透海岸方向",
        "palette": [
            ("#1BA6B8", "海水青蓝"),
            ("#EADDC4", "浅沙色"),
            ("#F6FBFA", "浪花白"),
            ("#064B73", "深海蓝"),
            ("#2F7D57", "棕榈绿"),
        ],
    },
    {
        "label": "森林 / 绿植",
        "keywords": ["森林", "山林", "树林", "绿植", "植物", "草地", "苔藓", "树木", "forest", "woods", "greenery"],
        "color_temperature": "中性或偏冷",
        "tint": "偏绿",
        "tone": "绿色、苔藓绿、深绿、暖棕",
        "brightness": "中等或偏暗",
        "contrast": "中",
        "saturation": "中",
        "vibrance": "中",
        "exposure": "正常",
        "texture": "自然",
        "clarity": "中",
        "dehaze": "轻微",
        "light_feel": "柔和自然光",
        "atmosphere": ["自然", "湿润", "安静", "层次", "纪实感"],
        "color_direction": "苔藓绿、深森林绿、树干棕、雾灰绿与暗部黑绿的自然纪实方向",
        "palette": [
            ("#5F7A3A", "苔藓绿"),
            ("#123B24", "深森林绿"),
            ("#7A5735", "树干棕"),
            ("#A7B8A1", "雾灰绿"),
            ("#081C13", "暗部黑绿"),
        ],
    },
    {
        "label": "星空 / 宇宙",
        "keywords": ["星空", "夜空", "银河", "宇宙", "星河", "星光", "星夜", "milky way", "galaxy", "space"],
        "color_temperature": "偏冷",
        "tint": "偏洋红",
        "tone": "深蓝、靛蓝、紫蓝、银白星光",
        "brightness": "偏暗",
        "contrast": "高",
        "saturation": "中到高",
        "vibrance": "高",
        "exposure": "偏暗",
        "texture": "强化",
        "clarity": "高",
        "dehaze": "明显",
        "light_feel": "夜景星光与冷色环境光",
        "atmosphere": ["神秘", "辽阔", "夜景", "梦幻", "宇宙感"],
        "color_direction": "深蓝黑、靛蓝、冷紫、银白星光与暗灰蓝的高反差夜空方向",
        "palette": [
            ("#050B1E", "深蓝黑"),
            ("#182A7A", "靛蓝"),
            ("#5A3B8A", "冷紫"),
            ("#DDE7F2", "银白星光"),
            ("#29364F", "暗灰蓝"),
        ],
    },
    {
        "label": "简约 / 极简",
        "keywords": ["简约", "极简", "干净", "白底", "留白", "白背景", "克制", "minimal", "minimalist", "clean"],
        "color_temperature": "中性",
        "tint": "中性",
        "tone": "白、浅灰、中性灰、低饱和",
        "brightness": "偏亮",
        "contrast": "低到中",
        "saturation": "低",
        "vibrance": "低",
        "exposure": "偏亮",
        "texture": "柔和",
        "clarity": "中",
        "dehaze": "无",
        "light_feel": "干净柔和的棚拍光或自然漫射光",
        "atmosphere": ["干净", "克制", "留白", "高级", "现代"],
        "color_direction": "柔白、浅灰、中性灰、深灰与少量低饱和辅助色的现代极简方向",
        "palette": [
            ("#FAFAF7", "柔白"),
            ("#E6E7E3", "浅灰"),
            ("#A8AAA7", "中性灰"),
            ("#3E4142", "深灰"),
            ("#C9D2CC", "低饱和辅助色"),
        ],
    },
    {
        "label": "健身房 / 运动",
        "keywords": ["健身房", "运动", "肌肉", "器械", "训练", "力量", "哑铃", "跑步", "gym", "fitness", "workout"],
        "color_temperature": "中性或偏冷",
        "tint": "中性",
        "tone": "金属灰、深灰、冷白灯、肤色、暗部黑",
        "brightness": "中等",
        "contrast": "中到高",
        "saturation": "低到中",
        "vibrance": "中",
        "exposure": "正常",
        "texture": "强化",
        "clarity": "高",
        "dehaze": "轻微",
        "light_feel": "冷白顶光与硬朗轮廓光",
        "atmosphere": ["力量", "硬朗", "运动感", "干净", "结构感"],
        "color_direction": "冷灰、金属灰、肤色暖调、黑位与冷白高光的运动结构方向",
        "palette": [
            ("#7B858C", "冷灰"),
            ("#555E64", "金属灰"),
            ("#C58F72", "肤色暖调"),
            ("#111417", "黑位"),
            ("#EDF3F5", "冷白高光"),
        ],
    },
    {
        "label": "咖啡馆 / 胶片复古",
        "keywords": ["咖啡馆", "咖啡", "秋季", "暖棕", "胶片", "复古", "怀旧", "奶油", "cafe", "coffee", "autumn", "film"],
        "color_temperature": "偏暖",
        "tint": "偏洋红",
        "tone": "暖棕、咖啡色、橙黄、米白",
        "brightness": "中等",
        "contrast": "中等偏低",
        "saturation": "低到中",
        "vibrance": "中",
        "exposure": "正常",
        "texture": "柔和",
        "clarity": "中",
        "dehaze": "轻微",
        "light_feel": "暖调窗光与柔和环境光",
        "atmosphere": ["温暖", "怀旧", "柔和", "生活感", "胶片感"],
        "color_direction": "咖啡棕、奶油白、暖橙、暗棕与胶片灰的暖棕复古方向",
        "palette": [
            ("#7A4F35", "咖啡棕"),
            ("#F1DFC6", "奶油白"),
            ("#C6783D", "暖橙"),
            ("#3B2418", "暗棕"),
            ("#8B8278", "胶片灰"),
        ],
    },
    {
        "label": "赛博 / 霓虹",
        "keywords": ["赛博", "霓虹", "未来", "蓝紫", "雨夜", "科技", "潮湿", "反光", "cyber", "neon", "futuristic"],
        "color_temperature": "偏冷",
        "tint": "偏洋红",
        "tone": "冷蓝、紫色、霓虹粉、黑位",
        "brightness": "偏暗",
        "contrast": "高",
        "saturation": "高",
        "vibrance": "高",
        "exposure": "偏暗",
        "texture": "强化",
        "clarity": "高",
        "dehaze": "明显",
        "light_feel": "霓虹边缘光与潮湿反光",
        "atmosphere": ["未来感", "科技感", "夜景", "潮湿反光", "强对比"],
        "color_direction": "霓虹蓝、紫色、玫红、黑色与冷青的高饱和未来夜景方向",
        "palette": [
            ("#00A8FF", "霓虹蓝"),
            ("#6D32B8", "紫色"),
            ("#FF3AAE", "玫红"),
            ("#05070D", "黑色"),
            ("#13D7C8", "冷青"),
        ],
    },
    {
        "label": "食物 / 餐厅",
        "keywords": ["食物", "菜品", "饮品", "甜品", "餐厅", "美食", "食材", "烘焙", "food", "dessert", "restaurant"],
        "color_temperature": "中性偏暖",
        "tint": "中性",
        "tone": "奶油白、食材原色、浅木色、自然高光",
        "brightness": "偏亮",
        "contrast": "中",
        "saturation": "中",
        "vibrance": "中",
        "exposure": "偏亮",
        "texture": "自然",
        "clarity": "中",
        "dehaze": "无",
        "light_feel": "清透自然光",
        "atmosphere": ["清透", "干净", "自然光", "新鲜感", "食欲感"],
        "color_direction": "奶油白、浅木棕、食材暖色、清透高光与柔灰阴影的自然食物摄影方向",
        "palette": [
            ("#FFF2D8", "奶油白"),
            ("#B88A58", "浅木棕"),
            ("#E47D3C", "食材暖色"),
            ("#F8FFE8", "清透高光"),
            ("#B7B0A8", "柔灰阴影"),
        ],
    },
    {
        "label": "黑白 / 纪实街头",
        "keywords": ["黑白", "高级灰", "纪实", "街头", "灰阶", "单色", "monochrome", "black and white", "street"],
        "color_temperature": "中性",
        "tint": "中性",
        "tone": "黑白灰阶",
        "brightness": "中等",
        "contrast": "中到高",
        "saturation": "极低",
        "vibrance": "低",
        "exposure": "正常",
        "texture": "强化",
        "clarity": "高",
        "dehaze": "轻微",
        "light_feel": "方向明确的纪实光线",
        "atmosphere": ["纪实", "极简", "情绪", "结构", "颗粒感"],
        "color_direction": "黑、深灰、中灰、浅灰与白组成的黑白灰阶纪实方向",
        "palette": [
            ("#050505", "黑"),
            ("#2F3032", "深灰"),
            ("#7C7C7C", "中灰"),
            ("#D1D1D1", "浅灰"),
            ("#FAFAFA", "白"),
        ],
    },
]


TEXT_FALLBACK_PALETTE = [
    ("#F2F2F2", "通用柔白"),
    ("#C9C9C9", "通用浅灰"),
    ("#8A8A8A", "通用中性灰"),
    ("#3A3A3A", "通用深灰"),
    ("#111111", "通用黑位"),
]

SCENE_PALETTE_ROLES = ["建议主色", "建议辅助色", "建议高光色", "建议阴影色", "建议黑位"]


STYLE_TEMPLATES = {
    "自动匹配 / 不指定模板": None,
    "日式清新冷色调": {
        "name": "日式清新冷色调",
        "scene": "生活方式、人像、空间、海边、健身房、干净商业图",
        "mood": "清冷、通透、自然、空气感强",
        "temperature": "偏冷",
        "tint": "中性",
        "exposure": "偏亮",
        "contrast": "低",
        "saturation": "低",
        "style_advice": "降低整体饱和度，保留浅色高光和蓝青冷色环境，画面保持干净、轻盈、留白充足。",
        "palette": ["#DCE7E8", "#AFC5CC", "#7E9EAA", "#F4F6F3", "#435A62"],
        "keywords": ["日式清新", "冷色调", "自然光", "空气感", "干净背景", "低饱和蓝青"],
        "negative_keywords": ["过度暖黄", "脏灰", "高饱和", "厚重阴影", "杂乱背景"],
        "preserve": ["主体轮廓", "自然光方向", "干净空间", "浅色高光"],
        "avoid": ["颜色过艳", "画面过暗", "背景杂物", "皮肤或主体偏青过度"],
    },
    "电影感低调青橙": {
        "name": "电影感低调青橙",
        "scene": "人像、街景、运动、夜景、剧情感商业视觉",
        "mood": "低调、戏剧化、冷暖对比、电影氛围",
        "temperature": "混合",
        "tint": "中性",
        "exposure": "偏暗",
        "contrast": "高",
        "saturation": "中",
        "style_advice": "用青蓝阴影和暖橙高光形成冷暖分离，压低整体曝光，保留强烈明暗层次。",
        "palette": ["#102B34", "#1E5C66", "#D9823B", "#F0B46C", "#0B1116"],
        "keywords": ["电影感", "青橙色调", "低调", "强对比", "阴影偏青", "高光偏暖"],
        "negative_keywords": ["平光", "灰蒙", "过曝", "肤色过橙", "对比不足"],
        "preserve": ["主体脸部可读性", "轮廓光", "暗部氛围", "高光层次"],
        "avoid": ["黑位压死", "高光死白", "色彩断层", "过度 HDR"],
    },
    "高级灰": {
        "name": "高级灰",
        "scene": "产品、空间、品牌视觉、人像、商业海报",
        "mood": "克制、高级、安静、低饱和",
        "temperature": "中性",
        "tint": "中性",
        "exposure": "正常",
        "contrast": "中",
        "saturation": "低",
        "style_advice": "控制色彩数量，降低饱和度，强调灰阶层次和材质质感，避免强烈色彩抢主体。",
        "palette": ["#D8D6CF", "#A7A9A5", "#737875", "#EEECE6", "#303437"],
        "keywords": ["高级灰", "低饱和", "克制", "干净", "质感", "灰阶层次"],
        "negative_keywords": ["廉价滤镜", "颜色杂乱", "过高饱和", "强烈偏色", "质感丢失"],
        "preserve": ["材质纹理", "干净构图", "灰阶层次", "主体质感"],
        "avoid": ["画面发脏", "灰到没有层次", "主体不清晰", "色彩过多"],
    },
    "柔光胶片": {
        "name": "柔光胶片",
        "scene": "人像、婚礼、生活记录、静物、旅行",
        "mood": "柔和、怀旧、颗粒感、温柔",
        "temperature": "偏暖",
        "tint": "偏洋红",
        "exposure": "正常",
        "contrast": "低",
        "saturation": "中",
        "style_advice": "使用柔和高光、浅黑位和轻微颗粒感，颜色偏暖，整体反差不要过硬。",
        "palette": ["#E9D2B8", "#C99474", "#9B6B5A", "#F2E8D8", "#4D403A"],
        "keywords": ["柔光", "胶片感", "暖色", "浅黑位", "轻微颗粒", "温柔人像"],
        "negative_keywords": ["过度锐化", "塑料皮肤", "强硬阴影", "高饱和橙色", "过度磨皮"],
        "preserve": ["自然肤色", "柔和高光", "生活感", "轻微纹理"],
        "avoid": ["锐化过强", "肤色蜡感", "噪点过脏", "反差过硬"],
    },
    "高端暗金色调": {
        "name": "高端暗金色调",
        "scene": "奢侈品、珠宝、酒类、商业人像、夜景空间",
        "mood": "高级、神秘、暗调、金色点缀",
        "temperature": "偏暖",
        "tint": "中性",
        "exposure": "偏暗",
        "contrast": "高",
        "saturation": "中",
        "style_advice": "压低环境亮度，强化深黑与金色高光，让金色成为视觉焦点，同时保持主体质感。",
        "palette": ["#12100D", "#3A2B1B", "#B8863B", "#E0B76E", "#6F522A"],
        "keywords": ["暗金", "高端", "奢华", "深黑背景", "金色高光", "强质感"],
        "negative_keywords": ["廉价金黄", "过曝金色", "背景杂乱", "灰雾感", "质感塑料"],
        "preserve": ["主体轮廓", "金色高光", "深色背景", "材质反光"],
        "avoid": ["金色过饱和", "黑位完全压死", "主体不清", "过度锐化"],
    },
    "山野自然纪实": {
        "name": "山野自然纪实",
        "scene": "户外、山野、露营、旅行、自然生活方式",
        "mood": "自然、真实、松弛、纪实",
        "temperature": "中性",
        "tint": "偏绿",
        "exposure": "正常",
        "contrast": "中",
        "saturation": "中",
        "style_advice": "保留自然环境色，绿色不要过荧光，整体质感真实，像纪实摄影成片。",
        "palette": ["#6F7D57", "#AFA17B", "#D7C8A5", "#48513E", "#8A6A4B"],
        "keywords": ["山野", "自然", "纪实", "绿色", "土色", "真实光线"],
        "negative_keywords": ["荧光绿", "过度 HDR", "天空过蓝", "皮肤偏绿", "假滤镜感"],
        "preserve": ["自然环境", "真实纹理", "户外光线", "人物生活感"],
        "avoid": ["绿色过艳", "画面太假", "过度清晰", "阴影不自然"],
    },
    "复古胶片暖色调": {
        "name": "复古胶片暖色调",
        "scene": "街拍、人像、旅行、咖啡馆、复古商业视觉",
        "mood": "怀旧、温暖、柔和、颗粒感",
        "temperature": "偏暖",
        "tint": "偏洋红",
        "exposure": "正常",
        "contrast": "中",
        "saturation": "中",
        "style_advice": "偏暖色白平衡，加入柔和黄橙和轻微洋红，黑位略浅，形成怀旧胶片感。",
        "palette": ["#D9A15F", "#B66D45", "#F0D7A7", "#7B4B36", "#3F302B"],
        "keywords": ["复古", "胶片", "暖色", "浅黑位", "颗粒", "怀旧"],
        "negative_keywords": ["过度橙黄", "肤色脏", "颜色断层", "高反差数码感", "锐化过强"],
        "preserve": ["自然肤色", "暖色环境", "生活感", "胶片颗粒"],
        "avoid": ["黄色污染", "暗部太脏", "饱和度失控", "肤色不自然"],
    },
    "赛博冷蓝霓虹": {
        "name": "赛博冷蓝霓虹",
        "scene": "夜景、科技视觉、舞台、潮流人像、游戏感海报",
        "mood": "未来感、冷蓝、霓虹、高反差",
        "temperature": "偏冷",
        "tint": "偏洋红",
        "exposure": "偏暗",
        "contrast": "高",
        "saturation": "高",
        "style_advice": "保留暗部环境，用蓝紫霓虹和洋红点缀塑造未来感，注意主体边缘光和局部高亮。",
        "palette": ["#081522", "#005CFF", "#14D8FF", "#B026FF", "#FF4FD8"],
        "keywords": ["赛博", "冷蓝", "霓虹", "未来感", "高饱和", "夜景"],
        "negative_keywords": ["白天平光", "低饱和", "霓虹溢出", "主体看不清", "杂乱灯牌"],
        "preserve": ["主体轮廓", "霓虹光源", "暗部环境", "反光质感"],
        "avoid": ["颜色糊成一片", "霓虹过曝", "主体丢失", "噪点过多"],
    },
    "极简干净白背景": {
        "name": "极简干净白背景",
        "scene": "产品图、电商、证件感人像、品牌视觉、干净海报",
        "mood": "极简、明亮、干净、专业",
        "temperature": "中性",
        "tint": "中性",
        "exposure": "偏亮",
        "contrast": "低",
        "saturation": "低",
        "style_advice": "保持白背景干净，主体清晰，阴影柔和，颜色数量少，适合商业展示。",
        "palette": ["#FFFFFF", "#F2F2EE", "#D9DAD6", "#B8BBB8", "#303233"],
        "keywords": ["极简", "白背景", "干净", "商业", "柔和阴影", "低饱和"],
        "negative_keywords": ["背景脏污", "杂物", "阴影过硬", "过曝丢细节", "颜色杂乱"],
        "preserve": ["主体边缘", "产品材质", "白背景", "柔和阴影"],
        "avoid": ["背景不纯", "主体发灰", "边缘毛糙", "过度磨皮或去质感"],
    },
    "暗调情绪人像": {
        "name": "暗调情绪人像",
        "scene": "人像、艺术照、情绪片、封面、私房或室内氛围",
        "mood": "安静、深沉、情绪化、低调",
        "temperature": "偏冷",
        "tint": "中性",
        "exposure": "偏暗",
        "contrast": "高",
        "saturation": "低",
        "style_advice": "压低环境亮度，保留面部关键光和眼神，高光克制，暗部有层次而不是死黑。",
        "palette": ["#111418", "#2D343A", "#55616A", "#A6A095", "#D8C8B5"],
        "keywords": ["暗调人像", "情绪", "低饱和", "侧光", "深色背景", "克制高光"],
        "negative_keywords": ["面部过暗", "黑位压死", "肤色灰脏", "背景杂乱", "眼神无光"],
        "preserve": ["面部关键光", "眼神", "轮廓", "暗部层次"],
        "avoid": ["主体不可读", "暗部死黑", "肤色失真", "过度锐化"],
    },
}


TEMPLATE_LOCAL_INFO = {
    "日式清新冷色调": {
        "template_id": "japanese_clean_cool",
        "pinterest_keywords": "japanese clean cool tone photography natural light airy aesthetic",
    },
    "电影感低调青橙": {
        "template_id": "cinematic_teal_orange",
        "pinterest_keywords": "cinematic teal orange low key photography dramatic light",
    },
    "高级灰": {
        "template_id": "premium_grey",
        "pinterest_keywords": "luxury product photography grey background premium commercial lighting",
    },
    "柔光胶片": {
        "template_id": "soft_light_film",
        "pinterest_keywords": "soft light film photography warm portrait gentle grain aesthetic",
    },
    "高端暗金色调": {
        "template_id": "luxury_dark_gold",
        "pinterest_keywords": "luxury dark gold photography premium product lighting black background",
    },
    "山野自然纪实": {
        "template_id": "mountain_natural_documentary",
        "pinterest_keywords": "mountain outdoor documentary photography natural light earthy tones",
    },
    "复古胶片暖色调": {
        "template_id": "vintage_warm_film",
        "pinterest_keywords": "vintage warm film photography nostalgic grain golden tone",
    },
    "赛博冷蓝霓虹": {
        "template_id": "cyber_cool_blue_neon",
        "pinterest_keywords": "cyberpunk cool blue neon photography futuristic night portrait",
    },
    "极简干净白背景": {
        "template_id": "minimal_clean_white",
        "pinterest_keywords": "minimal clean white background product photography soft shadow",
    },
    "暗调情绪人像": {
        "template_id": "dark_moody_portrait",
        "pinterest_keywords": "dark moody portrait photography low key emotional lighting",
    },
}


def build_pinterest_search_url(keywords):
    return f"{PINTEREST_SEARCH_BASE_URL}{quote_plus(keywords)}"


def build_google_images_search_url(keywords):
    return f"{GOOGLE_IMAGES_SEARCH_BASE_URL}{quote_plus(keywords)}"


def build_bing_images_search_url(keywords):
    return f"{BING_IMAGES_SEARCH_BASE_URL}{quote_plus(keywords)}"


def build_search_links(keywords):
    return {
        "pinterest": build_pinterest_search_url(keywords),
        "google_images": build_google_images_search_url(keywords),
        "bing_images": build_bing_images_search_url(keywords),
    }


def build_search_keywords(text):
    cleaned_text = text.strip()
    if not cleaned_text:
        return ""

    exact_match = EXACT_SEARCH_QUERY_MAP.get(cleaned_text)
    if exact_match:
        return exact_match

    translated_parts = []
    remaining_text = cleaned_text
    translation_items = sorted(SEARCH_TRANSLATIONS.items(), key=lambda item: len(item[0]), reverse=True)

    for source_text, target_text in translation_items:
        if source_text in remaining_text:
            translated_parts.append(target_text)
            remaining_text = remaining_text.replace(source_text, " ")

    ascii_parts = [part.strip() for part in remaining_text.split() if part.strip()]
    translated_parts.extend(ascii_parts)
    translated_parts = unique_preserve_order(translated_parts)

    if not translated_parts:
        translated_parts = ["visual style inspiration"]

    modifiers = []
    if any(keyword in cleaned_text for keyword in ["蒸汽波", "潮流", "梦幻"]):
        modifiers.append("aesthetic")
    if any(keyword in cleaned_text for keyword in ["废土", "婚礼", "电影感", "史诗"]):
        modifiers.append("cinematic photography")
    if any(keyword in cleaned_text for keyword in ["赛博", "霓虹", "未来"]):
        modifiers.append("neon atmosphere")
    if any(keyword in cleaned_text for keyword in ["贵州", "苗寨", "雨后", "纪实", "街头"]):
        modifiers.append("documentary photography")
    if not modifiers:
        modifiers.append("photography inspiration")

    modifiers.append("color palette")
    return " ".join(unique_preserve_order(translated_parts + modifiers))


def build_template_search_keywords(template):
    keyword_parts = []

    for field_name in ["template_name", "name", "description"]:
        value = template.get(field_name)
        if value:
            keyword_parts.append(str(value))

    for field_name in ["tags", "prompt_keywords", "keywords"]:
        values = template.get(field_name) or []
        if isinstance(values, list):
            keyword_parts.extend(str(value) for value in values)
        elif values:
            keyword_parts.append(str(values))

    keywords = " ".join(keyword_parts).strip()
    return keywords or "photography visual style inspiration"


def ensure_template_pinterest_url(template):
    search_url = template.get("pinterest_search_url", "").strip()
    if search_url:
        template["pinterest_search_url"] = search_url
        return

    keywords = template.get("pinterest_keywords", "").strip() or build_template_search_keywords(template)
    template["pinterest_keywords"] = keywords
    template["pinterest_search_url"] = build_pinterest_search_url(keywords)


def get_template_folder(template):
    return TEMPLATE_ASSETS_DIR / template["template_id"]


def get_template_expected_cover_path(template):
    return Path("assets") / "templates" / template["template_id"] / "cover.jpg"


def get_template_cover_path(template):
    template_folder = get_template_folder(template)
    for file_name in ["cover.jpg", "cover.png", "cover.webp"]:
        cover_path = template_folder / file_name
        if cover_path.exists():
            return cover_path
    return None


def load_template_metadata(template):
    template_id = template.get("template_id")
    if not template_id:
        return {}

    metadata_path = TEMPLATE_ASSETS_DIR / template_id / "metadata.json"
    return read_metadata_file(metadata_path)


def read_metadata_file(metadata_path):
    if not metadata_path.exists():
        return {}

    try:
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            return json.load(metadata_file)
    except (json.JSONDecodeError, OSError):
        return {}


def normalize_metadata_template(metadata):
    template_id = metadata.get("template_id")
    template_name = metadata.get("template_name") or metadata.get("name")
    palette = metadata.get("palette") or FALLBACK_TEMPLATE_PALETTE.copy()

    if not template_id or not template_name or not palette:
        return None

    style_info = metadata.get("lightroom_style", {})
    if not isinstance(style_info, dict):
        style_info = {}

    tags = metadata.get("tags", [])
    suitable_for = metadata.get("suitable_for", [])
    prompt_keywords = metadata.get("prompt_keywords", tags)
    negative_keywords = metadata.get("negative_keywords", [])
    preserve_elements = metadata.get("preserve_elements", [])
    avoid_elements = metadata.get("avoid_elements", [])
    description = metadata.get("description", "")

    keywords_text = " ".join(prompt_keywords).lower()
    if "冷" in keywords_text or "blue" in keywords_text or "冬" in keywords_text:
        default_temperature = "偏冷"
    elif "暖" in keywords_text or "orange" in keywords_text or "gold" in keywords_text or "秋" in keywords_text:
        default_temperature = "偏暖"
    else:
        default_temperature = "中性"

    if "高饱和" in keywords_text:
        default_saturation = "高"
    elif "低饱和" in keywords_text or "黑白" in keywords_text:
        default_saturation = "低"
    else:
        default_saturation = "中"

    return {
        "template_id": template_id,
        "name": template_name,
        "template_name": template_name,
        "tags": tags,
        "description": description,
        "scene": "、".join(suitable_for) if isinstance(suitable_for, list) else str(suitable_for),
        "suitable_for": suitable_for,
        "mood": description,
        "temperature": style_info.get("temperature", default_temperature),
        "tint": style_info.get("tint", "中性"),
        "exposure": style_info.get("exposure", "正常"),
        "contrast": style_info.get("contrast", "中"),
        "saturation": style_info.get("saturation", default_saturation),
        "style_advice": style_info.get("style_advice", description),
        "lightroom_style": style_info,
        "palette": palette,
        "keywords": prompt_keywords,
        "prompt_keywords": prompt_keywords,
        "negative_keywords": negative_keywords,
        "preserve": preserve_elements,
        "preserve_elements": preserve_elements,
        "avoid": avoid_elements,
        "avoid_elements": avoid_elements,
        "manual_reference_instruction": metadata.get("manual_reference_instruction", ""),
        "pinterest_keywords": metadata.get("pinterest_keywords", ""),
        "pinterest_search_url": metadata.get("pinterest_search_url", ""),
}


def ensure_template_palette(template):
    if not template.get("palette"):
        template["palette"] = FALLBACK_TEMPLATE_PALETTE.copy()


def enrich_style_templates():
    for template_name, template in STYLE_TEMPLATES.items():
        if template is None:
            continue

        local_info = TEMPLATE_LOCAL_INFO.get(template_name, {})
        template.update(local_info)

        metadata = load_template_metadata(template)
        if metadata:
            normalized_template = normalize_metadata_template(metadata)
            template.update(normalized_template or metadata)

        ensure_template_pinterest_url(template)
        ensure_template_palette(template)
        template["expected_cover_path"] = str(get_template_expected_cover_path(template)).replace("\\", "/")

    if not TEMPLATE_ASSETS_DIR.exists():
        return

    for metadata_path in TEMPLATE_ASSETS_DIR.glob("*/metadata.json"):
        metadata = read_metadata_file(metadata_path)
        normalized_template = normalize_metadata_template(metadata)
        if not normalized_template:
            continue

        template_name = normalized_template["name"]
        if template_name in STYLE_TEMPLATES:
            STYLE_TEMPLATES[template_name].update(normalized_template)
        else:
            STYLE_TEMPLATES[template_name] = normalized_template

        template = STYLE_TEMPLATES[template_name]
        ensure_template_pinterest_url(template)
        ensure_template_palette(template)
        template["expected_cover_path"] = str(get_template_expected_cover_path(template)).replace("\\", "/")


def get_input_mode(has_image, has_text, has_search_reference=False):
    if has_image and has_text:
        return "image_text"
    if has_image:
        return "image_only"
    if has_text and has_search_reference:
        return "text_search_image"
    if has_text:
        return "text_only"
    if has_search_reference:
        return "image_only"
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


def analyze_pil_image(image):
    image = image.convert("RGB")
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


def analyze_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    return analyze_pil_image(image)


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


def unique_preserve_order(values):
    seen = set()
    ordered = []

    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)

    return ordered


def merge_text_values(values, separator=" / "):
    merged = unique_preserve_order(values)
    if not merged:
        return ""
    if len(merged) == 1:
        return merged[0]
    return separator.join(merged)


def find_scene_preset_matches(text):
    text_lower = text.lower()
    matched_presets = []

    for preset in TEXT_SCENE_PRESETS:
        hits = [keyword for keyword in preset["keywords"] if keyword.lower() in text_lower]
        if hits:
            matched_presets.append({"preset": preset, "hits": hits})

    return matched_presets


def build_scene_palette(matched_scene_presets):
    palette = []
    seen_hex = set()

    for item in matched_scene_presets:
        preset = item["preset"]
        for hex_value, description in preset["palette"]:
            normalized_hex = hex_value.upper()
            if normalized_hex in seen_hex:
                continue
            seen_hex.add(normalized_hex)
            palette.append(
                {
                    "rgb": hex_to_rgb(normalized_hex),
                    "hex": normalized_hex,
                    "description": description,
                    "role": (
                        SCENE_PALETTE_ROLES[len(palette)]
                        if len(palette) < len(SCENE_PALETTE_ROLES)
                        else f"建议颜色{len(palette) + 1}"
                    ),
                    "temperature_family": classify_color_temperature(hex_to_rgb(normalized_hex)),
                }
            )

    return palette


def build_scene_negative_keywords(matched_scene_presets):
    keywords = ["颜色杂乱", "严重偏色", "不自然光线", "主体不清", "低质感", "明显 AI 痕迹"]

    for item in matched_scene_presets:
        preset = item["preset"]
        brightness = preset.get("brightness", "")
        contrast = preset.get("contrast", "")
        saturation = preset.get("saturation", "")

        if "偏暗" in brightness:
            keywords.append("过曝")
        if "偏亮" in brightness:
            keywords.append("欠曝")
        if "高" in contrast:
            keywords.append("灰蒙")
        if "低" in contrast:
            keywords.append("反差过硬")
        if "高" in saturation:
            keywords.append("饱和度失控")
        if "低" in saturation:
            keywords.append("画面发灰")

    return unique_preserve_order(keywords)


def build_scene_analysis(text, matched_scene_presets):
    if not matched_scene_presets:
        return {
            "matched_scenes": [],
            "matched_keywords": {},
            "scene_palette": [],
            "color_direction": "",
            "atmosphere": [],
            "lightroom_style": {},
            "prompt_keywords": [],
            "negative_keywords": [],
        }

    matched_scenes = []
    matched_keywords = {}
    atmosphere = []
    prompt_keywords = []
    lightroom_fields = {
        "temperature": [],
        "tint": [],
        "tone": [],
        "brightness": [],
        "contrast": [],
        "saturation": [],
        "vibrance": [],
        "exposure": [],
        "texture": [],
        "clarity": [],
        "dehaze": [],
        "light_feel": [],
        "color_direction": [],
    }

    for item in matched_scene_presets:
        preset = item["preset"]
        matched_scenes.append(preset["label"])
        matched_keywords[preset["label"]] = item["hits"]
        atmosphere.extend(preset.get("atmosphere", []))
        prompt_keywords.extend(item["hits"])
        prompt_keywords.extend(preset.get("atmosphere", []))
        prompt_keywords.extend([preset.get("tone", ""), preset.get("light_feel", "")])
        prompt_keywords.extend(description for _, description in preset.get("palette", []))

        lightroom_fields["temperature"].append(preset.get("color_temperature", ""))
        lightroom_fields["tint"].append(preset.get("tint", ""))
        lightroom_fields["tone"].append(preset.get("tone", ""))
        lightroom_fields["brightness"].append(preset.get("brightness", ""))
        lightroom_fields["contrast"].append(preset.get("contrast", ""))
        lightroom_fields["saturation"].append(preset.get("saturation", ""))
        lightroom_fields["vibrance"].append(preset.get("vibrance", ""))
        lightroom_fields["exposure"].append(preset.get("exposure", ""))
        lightroom_fields["texture"].append(preset.get("texture", ""))
        lightroom_fields["clarity"].append(preset.get("clarity", ""))
        lightroom_fields["dehaze"].append(preset.get("dehaze", ""))
        lightroom_fields["light_feel"].append(preset.get("light_feel", ""))
        lightroom_fields["color_direction"].append(preset.get("color_direction", ""))

    return {
        "matched_scenes": matched_scenes,
        "matched_keywords": matched_keywords,
        "scene_palette": build_scene_palette(matched_scene_presets),
        "color_direction": merge_text_values(lightroom_fields["color_direction"], "；"),
        "atmosphere": unique_preserve_order(atmosphere),
        "lightroom_style": {
            "temperature": merge_text_values(lightroom_fields["temperature"]),
            "tint": merge_text_values(lightroom_fields["tint"]),
            "tone": merge_text_values(lightroom_fields["tone"]),
            "brightness": merge_text_values(lightroom_fields["brightness"]),
            "contrast": merge_text_values(lightroom_fields["contrast"]),
            "saturation": merge_text_values(lightroom_fields["saturation"]),
            "vibrance": merge_text_values(lightroom_fields["vibrance"]),
            "exposure": merge_text_values(lightroom_fields["exposure"]),
            "texture": merge_text_values(lightroom_fields["texture"]),
            "clarity": merge_text_values(lightroom_fields["clarity"]),
            "dehaze": merge_text_values(lightroom_fields["dehaze"]),
            "light_feel": merge_text_values(lightroom_fields["light_feel"]),
            "color_direction": merge_text_values(lightroom_fields["color_direction"], "；"),
        },
        "prompt_keywords": unique_preserve_order(prompt_keywords),
        "negative_keywords": build_scene_negative_keywords(matched_scene_presets),
    }


def build_style_controls(exposure, contrast, tone, texture, text):
    is_bright = "偏亮" in exposure
    is_dark = "偏暗" in exposure
    has_low_contrast = "低" in contrast and "高" not in contrast
    has_high_contrast = "高" in contrast and "低" not in contrast
    has_filmic_tone = "电影感" in tone
    has_fresh_tone = "清新" in tone or "空气感" in text
    has_dark_tone = "暗调" in tone
    has_soft_texture = "柔和" in texture

    return {
        "highlights": "压低" if is_bright or has_filmic_tone else "建议保留",
        "shadows": "抬起" if has_fresh_tone else "建议压暗" if has_dark_tone or is_dark else "保留",
        "whites": "明亮" if is_bright else "柔和" if has_low_contrast or has_soft_texture else "正常",
        "blacks": "深黑" if is_dark or has_high_contrast else "浅黑" if has_low_contrast else "正常",
    }


def first_matched_label(matches, category, default):
    labels = list(matches[category].keys())
    return labels[0] if labels else default


def build_suggested_palette(text_analysis):
    if text_analysis.get("scene_palette"):
        return text_analysis["scene_palette"]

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


def hex_to_rgb(hex_value):
    clean_hex = hex_value.lstrip("#")
    return tuple(int(clean_hex[index : index + 2], 16) for index in (0, 2, 4))


def normalize_theme_color(color_value, fallback):
    if isinstance(color_value, str) and color_value.strip():
        return color_value.strip()
    return fallback


def color_with_alpha(color_value, alpha, fallback):
    normalized = normalize_theme_color(color_value, fallback)
    if normalized.startswith("#") and len(normalized) == 4:
        normalized = "#" + "".join(character * 2 for character in normalized[1:])
    if normalized.startswith("#") and len(normalized) == 7:
        red, green, blue = hex_to_rgb(normalized)
        return f"rgba({red}, {green}, {blue}, {alpha})"
    return normalized


def template_to_palette(template):
    colors = []
    roles = ["建议主色", "建议辅助色", "建议高光色", "建议阴影色", "建议黑位"]

    for index, hex_value in enumerate(template["palette"]):
        rgb = hex_to_rgb(hex_value)
        colors.append(
            {
                "rgb": rgb,
                "hex": hex_value.upper(),
                "description": describe_color(rgb),
                "role": roles[index] if index < len(roles) else "建议颜色",
                "temperature_family": classify_color_temperature(rgb),
            }
        )

    return colors


def dominant_colors_to_template_palette(dominant_colors):
    roles = ["建议主色", "建议辅助色", "建议高光色", "建议阴影色", "建议黑位"]
    palette = []

    for index, color in enumerate(dominant_colors[:5]):
        palette.append(
            {
                "rgb": color["rgb"],
                "hex": color["hex"],
                "description": color["description"],
                "role": roles[index] if index < len(roles) else "建议颜色",
                "proportion": color["proportion"],
                "temperature_family": color["temperature_family"],
            }
        )

    return palette


def template_to_style_estimate(template):
    exposure = template["exposure"]
    contrast = template["contrast"]
    saturation = template["saturation"]

    return {
        "temperature": template["temperature"],
        "tint": template["tint"],
        "exposure": exposure,
        "contrast": contrast,
        "highlights": "压低" if exposure == "偏亮" or contrast == "高" else "建议保留",
        "shadows": "抬起" if exposure == "偏暗" and contrast != "高" else "保留",
        "whites": "明亮" if exposure == "偏亮" else "柔和" if contrast == "低" else "正常",
        "blacks": "深黑" if exposure == "偏暗" or contrast == "高" else "浅黑" if contrast == "低" else "正常",
        "texture": "柔和" if contrast == "低" else "强化" if contrast == "高" else "自然",
        "clarity": contrast,
        "dehaze": "明显" if contrast == "高" else "轻微" if contrast == "中" else "无",
        "vibrance": "高" if saturation == "高" else "中" if saturation == "中" else "低",
        "saturation": saturation,
        "light_feel": "柔和自然光" if contrast == "低" else "方向感更强的光线" if contrast == "高" else "自然、有层次的光线",
        "color_direction": template["style_advice"],
    }


def build_template_analysis(template):
    if not template:
        return None

    ensure_template_palette(template)
    cover_path = get_template_cover_path(template)
    cover_analysis = None
    palette_source = "metadata"
    style_estimate = template_to_style_estimate(template)
    palette = template_to_palette(template)

    if cover_path:
        try:
            cover_image = Image.open(cover_path).convert("RGB")
            cover_analysis = analyze_pil_image(cover_image)
            style_estimate = cover_analysis["style_estimate"]
            palette = dominant_colors_to_template_palette(cover_analysis["dominant_colors"])
            palette_source = "cover"
        except (OSError, ValueError):
            cover_analysis = None

    return {
        "template": template,
        "style_estimate": style_estimate,
        "palette": palette,
        "palette_source": palette_source,
        "cover_path": cover_path,
        "cover_analysis": cover_analysis,
    }


def infer_text_style(text):
    matches = find_keyword_matches(text, KEYWORD_RULES)
    scene_match_data = build_scene_analysis(text, find_scene_preset_matches(text))
    search_query_en = build_search_keywords(text)
    search_links = build_search_links(search_query_en) if search_query_en else {}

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
    color_direction = "自然中性色彩"
    if color_temperature == "偏冷":
        color_direction = "蓝青、青灰、低饱和冷色方向"
    elif color_temperature == "偏暖":
        color_direction = "暖黄、橙金、柔和暖色方向"
    elif color_temperature == "混合":
        color_direction = "冷暖混合，保留局部暖光与冷色环境"

    if scene_match_data["matched_scenes"]:
        scene_style = scene_match_data["lightroom_style"]
        color_temperature = scene_style["temperature"] or color_temperature
        tint = scene_style["tint"] or tint
        tone = scene_style["tone"] or tone
        brightness = scene_style["brightness"] or brightness
        contrast = scene_style["contrast"] or contrast
        atmosphere = unique_preserve_order(scene_match_data["atmosphere"] + atmosphere)
        texture = scene_style["texture"] or texture
        clarity = scene_style["clarity"] or clarity
        dehaze = scene_style["dehaze"] or dehaze
        light_feel = scene_style["light_feel"] or light_feel
        saturation = scene_style["saturation"] or saturation
        vibrance = scene_style["vibrance"] or vibrance
        exposure = scene_style["exposure"] or exposure
        color_direction = scene_match_data["color_direction"] or color_direction

    controls = build_style_controls(exposure, contrast, tone, texture, text)

    style_estimate = {
        "temperature": color_temperature,
        "tint": tint,
        "exposure": exposure,
        "contrast": contrast,
        "highlights": controls["highlights"],
        "shadows": controls["shadows"],
        "whites": controls["whites"],
        "blacks": controls["blacks"],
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
            "scene_palette": scene_match_data["scene_palette"],
        }
    )

    return {
        "raw_text": text,
        "matches": matches,
        "matched_scenes": scene_match_data["matched_scenes"],
        "matched_keywords": scene_match_data["matched_keywords"],
        "scene_palette": scene_match_data["scene_palette"],
        "color_temperature": color_temperature,
        "tint": tint,
        "tone": tone,
        "brightness": brightness,
        "contrast": contrast,
        "atmosphere": atmosphere,
        "color_direction": color_direction,
        "lightroom_style": scene_match_data["lightroom_style"] or style_estimate,
        "prompt_keywords": scene_match_data["prompt_keywords"],
        "negative_keywords": scene_match_data["negative_keywords"],
        "search_query_en": search_query_en,
        "search_links": search_links,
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


def get_target_style(image_analysis=None, text_analysis=None, template_analysis=None):
    if template_analysis:
        return template_analysis["style_estimate"]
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


def format_template_palette_for_prompt(template_analysis):
    if not template_analysis:
        return ""

    color_parts = []
    for color in template_analysis["palette"]:
        proportion = color.get("proportion")
        proportion_text = f"，约 {format_percent(proportion)}" if proportion is not None else ""
        color_parts.append(
            f"{color['role']}：{color['description']} {color['hex']} {format_rgb(color['rgb'])}{proportion_text}"
        )
    return "；".join(color_parts)


def build_template_visual_summary(template_analysis):
    if not template_analysis:
        return ""

    if not template_analysis.get("cover_analysis"):
        return (
            "模板当前没有可分析的 cover 图片，色彩方向来自 metadata 预设色板："
            f"{format_template_palette_for_prompt(template_analysis)}。"
        )

    cover = template_analysis["cover_analysis"]
    style = cover["style_estimate"]
    return (
        "模板 cover 图片真实视觉分析："
        f"平均 RGB 为 {format_rgb(cover['average_rgb'])}；"
        f"真实主色与占比为 {format_palette_for_prompt(cover['dominant_colors'])}；"
        f"{cover['color_structure']}；"
        f"平均亮度约 {style['average_brightness']}，对比估算约 {style['contrast_value']}，"
        f"饱和度估算约 {style['saturation_value']}；"
        f"Temperature {style['temperature']}，Tint {style['tint']}，"
        f"Exposure {style['exposure']}，Contrast {style['contrast']}，"
        f"Highlights {style['highlights']}，Shadows {style['shadows']}，"
        f"Whites {style['whites']}，Blacks {style['blacks']}，"
        f"Texture {style['texture']}，Clarity {style['clarity']}，Dehaze {style['dehaze']}。"
    )


def build_style_analysis(
    mode,
    image_analysis=None,
    text_analysis=None,
    template_analysis=None,
    user_text="",
):
    if template_analysis:
        image_analysis = None
        text_analysis = None
        user_text = ""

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
        if text_analysis.get("matched_scenes"):
            lines.append(f"命中的场景预设：{'、'.join(text_analysis['matched_scenes'])}。")
            matched_scene_keywords = []
            for scene_name, keywords in text_analysis.get("matched_keywords", {}).items():
                matched_scene_keywords.append(f"{scene_name}：{'、'.join(keywords)}")
            if matched_scene_keywords:
                lines.append(f"命中的场景关键词：{'；'.join(matched_scene_keywords)}。")
        else:
            lines.append("未命中特定本地场景，当前文字仅提供搜索方向和风格方向。")

    if template_analysis:
        template = template_analysis["template"]
        lines.append(
            f"风格模板：{template['name']}。适用场景：{template['scene']}。"
            f"视觉氛围：{template['mood']}。"
        )
        lines.append(f"模板风格建议：{template['style_advice']}")
        lines.append(f"模板关键词：{'、'.join(template['keywords'])}。")
        lines.append(build_template_visual_summary(template_analysis))

    target = get_target_style(image_analysis, text_analysis, template_analysis)
    if target:
        lines.append("风格方向：")
        lines.extend(build_style_lines(target))

    if image_analysis and text_analysis and template_analysis:
        lines.append(
            "综合理解：图片是客观基础，文字是用户具体方向，模板是整体风格框架。"
            "最终调色应保留上传图片的主体、构图、基础明暗关系和色彩结构，"
            "再把文字需求融合到所选模板的视觉氛围与色板方向中。"
        )
    elif image_analysis and template_analysis:
        lines.append(
            "综合理解：图片分析提供原始客观基础，模板提供目标风格框架。"
            "最终调色应保留上传图片的主体、构图、基础明暗关系，同时向所选模板风格调整。"
        )
    elif text_analysis and template_analysis:
        lines.append(
            "综合理解：文字描述提供具体需求，模板提供风格框架。"
            "最终 prompt 应把用户描述落在模板的色彩、光线和氛围方向中。"
        )
    elif template_analysis:
        lines.append("综合理解：这是基于所选模板生成的风格方向和提示词。")
    elif image_analysis and text_analysis:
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


def build_prompt(
    mode,
    image_analysis=None,
    text_analysis=None,
    template_analysis=None,
    user_text="",
):
    if template_analysis:
        image_analysis = None
        text_analysis = None
        user_text = ""

    target = get_target_style(image_analysis, text_analysis, template_analysis)
    if target is None:
        return ""

    atmosphere = "自然"
    if template_analysis:
        atmosphere = template_analysis["template"]["mood"]
    elif text_analysis:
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
    scene_target = ""
    if text_analysis and text_analysis.get("matched_scenes"):
        scene_target = (
            f"命中的场景方向为{'、'.join(text_analysis['matched_scenes'])}；"
            f"场景关键词为{'、'.join(text_analysis['prompt_keywords'])}。"
        )
    text_direction_prompt = ""
    if text_analysis:
        text_direction_prompt = (
            "目标风格方向来自文字描述："
            f"文字目标色彩方向为 {text_analysis['style_estimate']['color_direction']}。"
        )

    template_prompt = ""
    if template_analysis:
        template = template_analysis["template"]
        template_visual_summary = build_template_visual_summary(template_analysis)
        template_prompt = (
            "模板风格段落："
            f"所选模板为“{template['name']}”，适用场景包括{template['scene']}，"
            f"视觉氛围为{template['mood']}。"
            f"推荐色板为：{format_template_palette_for_prompt(template_analysis)}。"
            f"{template_visual_summary}"
            f"模板关键词：{'、'.join(template['keywords'])}。"
            f"风格方向：{template['style_advice']}。"
            f"需要保留：{'、'.join(template['preserve'])}。"
            f"需要避免：{'、'.join(template['avoid'])}。"
        )

    if image_analysis and text_analysis and template_analysis:
        opening = (
            "基于当前分析结果，向该模板风格继续调整。"
            "以上传图片为客观基础，保留原图主体、构图、透视关系、主要明暗结构、真实纹理和色彩比例；"
            "以文字描述作为具体需求，以所选风格模板作为整体风格框架。"
            "最终画面需要整合三者：保留图片基础，把文字方向落到模板色板、光线和氛围中。"
        )
    elif image_analysis and template_analysis:
        opening = (
            "基于当前分析结果，向该模板风格继续调整。"
            "以上传图片为原始基础，保留主体、构图、基础明暗关系、空间关系和主要色彩结构；"
            "同时向所选风格模板调整，让参考图进入模板定义的视觉氛围。"
        )
    elif text_analysis and template_analysis:
        opening = (
            "基于当前分析结果，向该模板风格继续调整。"
            "以用户文字描述作为具体画面需求，以所选风格模板作为风格框架，"
            "生成适合 image2 图像编辑或图像生成工作流的调色提示词。"
        )
    elif template_analysis:
        opening = "根据所选风格模板生成完整摄影调色方向，用于 image2 图像编辑或图像生成工作流。"
    elif image_analysis and text_analysis:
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
        f"{image_base}{text_target}{scene_target}\n"
        f"{color_structure_prompt}{text_direction_prompt}\n"
        f"{template_prompt}\n\n"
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


def build_prompt_context(image_analysis=None, text_analysis=None, template_analysis=None, user_text=""):
    if template_analysis:
        image_analysis = None
        text_analysis = None
        user_text = ""

    target = get_target_style(image_analysis, text_analysis, template_analysis)
    if target is None:
        return None

    if template_analysis:
        template = template_analysis["template"]
        atmosphere = template["mood"]
        style_name = template["name"]
        template_palette = format_template_palette_for_prompt(template_analysis)
        template_visual_summary = build_template_visual_summary(template_analysis)
        preserve_items = "、".join(template["preserve"])
        avoid_items = "、".join(template["avoid"])
    else:
        template = None
        atmosphere = "、".join(text_analysis["atmosphere"]) if text_analysis else "基于参考图的真实色彩与光影氛围"
        style_name = "当前分析风格"
        template_palette = ""
        preserve_items = "主体身份、构图、关键物体位置、空间关系、真实材质、主要光线方向"
        avoid_items = "过曝、欠曝、严重偏色、主体变形、背景杂乱、低清晰度、色彩断层、脏灰色调"

    if image_analysis:
        image_source = (
            f"参考图尺寸 {image_analysis['width']} x {image_analysis['height']}，"
            f"平均色彩 {format_rgb(image_analysis['average_rgb'])}。"
        )
        palette_context = (
            f"参考图主色结构：{format_palette_for_prompt(image_analysis['dominant_colors'])}。"
            f"{image_analysis['color_structure']}"
        )
        if text_analysis:
            palette_context += (
                "目标色彩方向建议来自文字描述，不覆盖参考图真实主色："
                f"{text_analysis['style_estimate']['color_direction']}。"
            )
    elif text_analysis:
        image_source = "无参考图，当前结果仅用于搜索灵感辅助。"
        palette_context = ""
    elif template_analysis:
        image_source = "无参考图，当前结果来自所选风格模板。"
        palette_context = f"模板建议色板：{template_palette}。{template_visual_summary}"
    else:
        image_source = ""
        palette_context = ""

    text_context = f"用户文字描述：{user_text}。" if user_text else "用户未输入额外文字描述。"
    if text_analysis and text_analysis.get("matched_scenes"):
        text_context += (
            f"命中的场景预设：{'、'.join(text_analysis['matched_scenes'])}；"
            f"场景关键词：{'、'.join(text_analysis['prompt_keywords'])}。"
        )
    template_context = ""
    if template:
        template_context = (
            f"所选模板：{template['name']}；适用场景：{template['scene']}；"
            f"模板关键词：{'、'.join(template['keywords'])}；模板色板：{template_palette}；"
            f"{template_visual_summary}"
        )

    return {
        "target": target,
        "atmosphere": atmosphere,
        "style_name": style_name,
        "image_source": image_source,
        "text_context": text_context,
        "palette_context": palette_context,
        "template_context": template_context,
        "preserve_items": preserve_items,
        "avoid_items": avoid_items,
    }


def build_multi_version_prompts(image_analysis=None, text_analysis=None, template_analysis=None, user_text="", final_prompt=""):
    context = build_prompt_context(image_analysis, text_analysis, template_analysis, user_text)
    if context is None:
        return {}

    target = context["target"]
    style_controls = (
        f"Temperature {target['temperature']}，Tint {target['tint']}，"
        f"Exposure {target['exposure']}，Contrast {target['contrast']}，"
        f"Highlights {target['highlights']}，Shadows {target['shadows']}，"
        f"Whites {target['whites']}，Blacks {target['blacks']}，"
        f"Texture {target['texture']}，Clarity {target['clarity']}，Dehaze {target['dehaze']}，"
        f"Vibrance {target['vibrance']}，Saturation {target['saturation']}。"
    )

    image2_prompt = (
        "image2 图像编辑版：\n"
        "以输入图片为基础进行风格编辑，严格保留主体身份特征、面部结构、身体比例、构图、镜头视角、关键物体位置和真实材质细节。"
        f"{context['image_source']}{context['text_context']}{context['template_context']}"
        f"{context['palette_context']}"
        f"将整体风格调整为{context['atmosphere']}，色彩方向为{target['color_direction']}。"
        f"调整色温与色调：{target['temperature']}、{target['tint']}；"
        f"调整光线质感：{target['light_feel']}；"
        f"控制明度与对比：Exposure {target['exposure']}，Contrast {target['contrast']}。"
        "只改变色彩、光线、质感、空气感和整体氛围，不改变主体身份、不替换背景结构、不新增无关元素。"
        f"保留：{context['preserve_items']}。避免：{context['avoid_items']}。"
    )

    color_grading_prompt = (
        "摄影调色版：\n"
        f"根据当前分析结果进行摄影后期调色，目标风格为{context['style_name']}，整体氛围为{context['atmosphere']}。"
        f"{context['palette_context']}"
        f"调色控制建议：{style_controls}"
        f"光线方向：{target['light_feel']}；颜色方向：{target['color_direction']}。"
        "处理时保持自然肤色或主体真实颜色，保留高光层次和暗部体积，让画面像经过精细修图软件处理后的成片。"
    )

    poster_prompt = (
        "商业海报版：\n"
        f"基于{context['style_name']}建立商业广告或产品海报视觉。"
        "画面需要有明确视觉中心，主体突出，背景干净但有质感，光影层次清楚，色彩统一，留白合理。"
        f"{context['palette_context']}{context['template_context']}"
        f"整体氛围呈现{context['atmosphere']}，色彩方向为{target['color_direction']}，"
        f"对比为{target['contrast']}，清晰度为{target['clarity']}，质感为{target['texture']}。"
        "适合商业摄影、产品海报、品牌视觉或社交媒体主视觉；避免背景杂乱、廉价滤镜、文字区域拥挤和主体不清。"
    )

    realistic_prompt = (
        "写实生成版：\n"
        f"生成一张真实摄影质感的图像，整体风格参考{context['style_name']}，氛围为{context['atmosphere']}。"
        f"{context['text_context']}{context['template_context']}{context['palette_context']}"
        f"使用{target['light_feel']}，画面要有自然镜头感、真实空间关系、可信的材质细节和自然阴影。"
        f"色温为{target['temperature']}，Tint 为{target['tint']}，对比为{target['contrast']}，饱和度为{target['saturation']}。"
        "保持真实摄影而非插画感，避免过度锐化、塑料质感、不合理光影、AI 痕迹和过度 HDR。"
    )

    short_prompt = (
        f"{context['style_name']}，{context['atmosphere']}，{target['color_direction']}，"
        f"Temperature {target['temperature']}，Tint {target['tint']}，Exposure {target['exposure']}，"
        f"Contrast {target['contrast']}，Highlights {target['highlights']}，Shadows {target['shadows']}，"
        f"Texture {target['texture']}，Clarity {target['clarity']}，Vibrance {target['vibrance']}，"
        f"Saturation {target['saturation']}，{target['light_feel']}，{context['palette_context']}"
        "保留主体、构图、材质和真实光影，避免过曝、偏色、变形和杂乱背景。"
    )

    ultra_detailed_prompt = (
        "超详细控制版：\n"
        f"{final_prompt}\n\n"
        "补充控制说明：\n"
        f"1. 色彩结构：{context['palette_context']}\n"
        f"2. 光线控制：使用{target['light_feel']}，保留自然阴影、主体轮廓光和空间层次。\n"
        f"3. 构图控制：保留原始主体位置、画面重心、透视关系和关键物体，不随意裁切主体。\n"
        f"4. 质感控制：Texture {target['texture']}，Clarity {target['clarity']}，Dehaze {target['dehaze']}，细节真实但不过度锐化。\n"
        f"5. 明暗控制：Exposure {target['exposure']}，Contrast {target['contrast']}，Highlights {target['highlights']}，"
        f"Shadows {target['shadows']}，Whites {target['whites']}，Blacks {target['blacks']}。\n"
        f"6. 色彩强度：Vibrance {target['vibrance']}，Saturation {target['saturation']}，避免颜色失控和色彩断层。\n"
        f"7. 保留项：{context['preserve_items']}。\n"
        f"8. 避免项：{context['avoid_items']}，以及所有明显 AI 痕迹。"
    )

    return {
        "image2 编辑版": image2_prompt,
        "摄影调色版": color_grading_prompt,
        "商业海报版": poster_prompt,
        "写实生成版": realistic_prompt,
        "简短版": short_prompt,
        "超详细版": ultra_detailed_prompt,
    }


def build_negative_prompt(template_analysis=None):
    base_prompt = (
        "过曝, 欠曝, 高光死白, 黑位压死, 严重偏色, 脏灰色调, 色彩断层, "
        "过度锐化, 过度磨皮, 塑料质感, 不自然肤色, 主体变形, 五官变形, "
        "背景杂乱, 噪点过多, 低清晰度, 低质感, 过度 HDR, 风格不统一, "
        "不真实光线, 不合理阴影, AI 痕迹明显"
    )

    if not template_analysis:
        return base_prompt

    template = template_analysis["template"]
    return f"{base_prompt}, {', '.join(template['negative_keywords'])}, {', '.join(template['avoid'])}"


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

    lines = [
        f"- 色温：{text_analysis['color_temperature']}",
        f"- Tint：{text_analysis['tint']}",
        f"- 色调：{text_analysis['tone']}",
        f"- 明度倾向：{text_analysis['brightness']}",
        f"- 对比倾向：{text_analysis['contrast']}",
        f"- 氛围关键词：{'、'.join(text_analysis['atmosphere'])}",
    ]

    if text_analysis.get("matched_scenes"):
        lines.append(f"- 命中的场景类别：{'、'.join(text_analysis['matched_scenes'])}")
        matched_scene_keywords = []
        for scene_name, keywords in text_analysis.get("matched_keywords", {}).items():
            matched_scene_keywords.append(f"{scene_name}：{'、'.join(keywords)}")
        if matched_scene_keywords:
            lines.append(f"- 命中的关键词：{'；'.join(matched_scene_keywords)}")
    else:
        lines.append("- 命中的场景类别：未命中特定场景")
        lines.append("- 命中的关键词：未命中特定场景，当前文字仅提供搜索方向和风格方向")

    lines.append("- 说明：文字模式属于推断型分析，不包含真实 RGB、直方图或颜色占比。")
    return lines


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
        lines.append("### 文字灵感搜索辅助")
        lines.append(f"用户输入：{text_analysis.get('raw_text', '')}")
        lines.append(f"英文搜索关键词：{text_analysis.get('search_query_en', '')}")
        lines.append("请先从搜索结果中手动保存一张参考图并上传，再生成真实色板和完整 prompt。")

    return lines


def build_full_report(
    mode,
    image_analysis,
    text_analysis,
    template_analysis,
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

    if template_analysis:
        template = template_analysis["template"]
        lines.extend(
            [
                "## 风格模板",
                f"- 模板名称：{template['name']}",
                f"- 适用场景：{template['scene']}",
                f"- 视觉氛围：{template['mood']}",
                f"- 推荐色温：{template['temperature']}",
                f"- 推荐 Tint：{template['tint']}",
                f"- 明度倾向：{template['exposure']}",
                f"- 对比倾向：{template['contrast']}",
                f"- 饱和度倾向：{template['saturation']}",
                f"- 风格建议：{template['style_advice']}",
                f"- Prompt 关键词：{'、'.join(template['keywords'])}",
                f"- Negative prompt 关键词：{'、'.join(template['negative_keywords'])}",
                f"- 适合保留：{'、'.join(template['preserve'])}",
                f"- 应该避免：{'、'.join(template['avoid'])}",
                "",
                "### 模板推荐色板",
            ]
        )
        for color in template_analysis["palette"]:
            lines.append(f"- {color['role']}：{color['description']}，{color['hex']}，{format_rgb(color['rgb'])}")
        lines.append("")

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


def show_template_card(template_analysis):
    template = template_analysis["template"]

    st.write(f"**模板名称：** {template['name']}")
    st.write(f"**适用场景：** {template['scene']}")
    st.write(f"**视觉氛围：** {template['mood']}")
    st.write(f"**风格方向：** {template['style_advice']}")
    st.write(f"**模板提示词关键词：** {'、'.join(template['keywords'])}")
    st.write(f"**模板避免项：** {'、'.join(template['negative_keywords'])}")
    st.caption("模板色板为本地预设参考色，不是真实照片提取。")
    show_color_palette(template_analysis["palette"], show_proportion=False)


TEMPLATE_DISPLAY_NAMES = {
    "春季": "春季清新花影",
    "夏季": "夏季清透海岸",
    "秋季": "秋日暖棕胶片",
    "冬季": "冬季冷白蓝灰",
    "黑白": "高级黑白纪实",
    "食物：清透明亮": "清透自然光食物",
    "模糊背景": "浅景深柔焦背景",
    "高级感人物：London 金色调": "London 金色调人物",
    "日出日落霞光：高饱和橙色调": "高饱和橙紫霞光",
}


def get_template_display_name(template_name):
    return TEMPLATE_DISPLAY_NAMES.get(template_name, template_name)


def get_compact_tags(template, max_count=4):
    tags = template.get("tags") or template.get("keywords") or []
    return " · ".join(tags[:max_count])


def render_template_visual(template, cover_path, palette_html):
    if cover_path:
        image_suffix = Path(cover_path).suffix.lower()
        mime_type = "image/png" if image_suffix == ".png" else "image/webp" if image_suffix == ".webp" else "image/jpeg"
        encoded_image = base64.b64encode(Path(cover_path).read_bytes()).decode("utf-8")
        st.markdown(
            f"""
            <div class="template-cover">
                <img src="data:{mime_type};base64,{encoded_image}" alt="{template['name']}">
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="template-palette">{palette_html}</div>', unsafe_allow_html=True)


def get_donate_asset_path(filename):
    return DONATE_ASSETS_DIR / filename


def use_template(template, navigate_page=None):
    template_analysis = build_template_analysis(template)
    save_analysis_result(
        "template_only",
        None,
        None,
        template_analysis,
        "",
    )
    if navigate_page:
        set_current_page(navigate_page)
    st.rerun()


def render_template_cards(
    key_prefix,
    show_pinterest_button=True,
    button_label="使用此模板",
    navigate_page_on_use=None,
):
    template_items = [
        (name, template)
        for name, template in STYLE_TEMPLATES.items()
        if template is not None
    ]

    for row_start in range(0, len(template_items), 3):
        columns = st.columns(3)
        for column, (template_name, template) in zip(columns, template_items[row_start : row_start + 3]):
            with column:
                cover_path = get_template_cover_path(template)
                palette_html = "".join(
                    f'<div class="template-color" style="background:{hex_value};"></div>'
                    for hex_value in template["palette"]
                )
                display_name = get_template_display_name(template_name)
                display_tags = get_compact_tags(template)

                render_template_visual(template, cover_path, palette_html)
                st.markdown(f"**{display_name}**")
                st.caption(display_tags)

                if st.button(button_label, key=f"{key_prefix}_use_template_{template_name}", use_container_width=True):
                    use_template(template, navigate_page=navigate_page_on_use)

                if show_pinterest_button:
                    st.link_button(
                        "在 Pinterest 搜索类似风格",
                        template["pinterest_search_url"],
                        use_container_width=True,
                    )
                st.markdown('<div class="template-card-spacer"></div>', unsafe_allow_html=True)


def initialize_session_state():
    defaults = {
        "current_page": "home",
        "donate_page_locked": False,
        "active_mode": None,
        "active_template_id": None,
        "image_analysis": None,
        "text_analysis": None,
        "current_template_analysis": None,
        "current_mode": None,
        "style_analysis": "",
        "final_prompt": "",
        "negative_prompt": "",
        "multi_version_prompts": {},
        "result_signature": "",
        "has_analysis": False,
        "user_text": "",
        "search_reference_name": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_current_page(page_name):
    st.session_state.current_page = page_name


def build_result_signature(active_mode, image_analysis, text_analysis, template_analysis, user_text, final_prompt):
    image_part = "no-image"
    if image_analysis:
        image_part = "|".join(
            [
                str(image_analysis["width"]),
                str(image_analysis["height"]),
                format_rgb(image_analysis["average_rgb"]),
                image_analysis.get("color_structure", ""),
            ]
        )

    text_part = user_text or "no-text"
    template_part = "no-template"
    if template_analysis:
        template_part = template_analysis["template"].get("template_id", template_analysis["template"]["name"])

    raw_signature = "||".join([active_mode, image_part, text_part, template_part, final_prompt])
    return hashlib.sha256(raw_signature.encode("utf-8")).hexdigest()[:16]


def save_analysis_result(active_mode, image_analysis, text_analysis, template_analysis, user_text, search_reference_name=""):
    if active_mode == "template_only":
        image_analysis = None
        text_analysis = None
        user_text = ""
    else:
        template_analysis = None

    mode_label = ACTIVE_MODE_LABELS[active_mode]
    target_style = None if active_mode == "text_only" else get_target_style(image_analysis, text_analysis, template_analysis)
    if active_mode == "text_only":
        style_analysis = ""
        final_prompt = ""
        negative_prompt = ""
        multi_version_prompts = {}
    else:
        style_analysis = build_style_analysis(
            mode_label,
            image_analysis=image_analysis,
            text_analysis=text_analysis,
            template_analysis=template_analysis,
            user_text=user_text,
        )
        final_prompt = build_prompt(
            mode_label,
            image_analysis=image_analysis,
            text_analysis=text_analysis,
            template_analysis=template_analysis,
            user_text=user_text,
        )
        negative_prompt = build_negative_prompt(template_analysis)
        multi_version_prompts = build_multi_version_prompts(
            image_analysis=image_analysis,
            text_analysis=text_analysis,
            template_analysis=template_analysis,
            user_text=user_text,
            final_prompt=final_prompt,
        )
    result_signature = build_result_signature(
        active_mode,
        image_analysis,
        text_analysis,
        template_analysis,
        user_text,
        final_prompt,
    )

    for state_key in list(st.session_state.keys()):
        if state_key.startswith("multi_prompt_"):
            del st.session_state[state_key]

    st.session_state.active_mode = active_mode
    st.session_state.active_template_id = (
        template_analysis["template"].get("template_id") if template_analysis else None
    )
    st.session_state.image_analysis = image_analysis
    st.session_state.text_analysis = text_analysis
    st.session_state.current_template_analysis = template_analysis
    st.session_state.current_mode = mode_label
    st.session_state.style_analysis = style_analysis
    st.session_state.final_prompt = final_prompt
    st.session_state.negative_prompt = negative_prompt
    st.session_state.multi_version_prompts = multi_version_prompts
    st.session_state.result_signature = result_signature
    st.session_state.has_analysis = True
    st.session_state.user_text = user_text
    st.session_state.search_reference_name = search_reference_name

    return target_style


def render_text_search_helper(text_analysis, user_text, show_upload_hint=True):
    st.subheader("文字灵感搜索辅助")
    st.write(f"用户输入：{user_text}")
    st.write(f"英文搜索关键词：{text_analysis.get('search_query_en', '')}")

    search_links = text_analysis.get("search_links", {})
    if search_links:
        button_columns = st.columns(3)
        button_columns[0].link_button(
            "在 Pinterest 搜索类似风格",
            search_links["pinterest"],
            use_container_width=True,
        )
        button_columns[1].link_button(
            "在 Google Images 搜索类似风格",
            search_links["google_images"],
            use_container_width=True,
        )
        button_columns[2].link_button(
            "在 Bing Images 搜索类似风格",
            search_links["bing_images"],
            use_container_width=True,
        )

    if show_upload_hint:
        st.info("请从搜索结果中选择一张参考图并上传，app 将根据参考图提取真实色板和 prompt。")
        st.caption("应用不会自动抓取或下载网络图片，只会分析你手动保存并上传的本地参考图。")


def render_analysis_results(allowed_modes=None):
    image_analysis = st.session_state.image_analysis
    text_analysis = st.session_state.text_analysis
    template_analysis = st.session_state.current_template_analysis
    active_mode = st.session_state.active_mode

    if allowed_modes and active_mode not in allowed_modes:
        return

    target_style = None if active_mode == "text_only" else get_target_style(image_analysis, text_analysis, template_analysis)

    st.divider()
    st.subheader("当前模式")
    st.info(st.session_state.current_mode)

    if active_mode == "text_only" and text_analysis:
        render_text_search_helper(text_analysis, st.session_state.user_text, show_upload_hint=True)
        return

    if template_analysis:
        st.write(f"当前模板：{template_analysis['template']['name']}")
        st.caption("模板用途：使用 metadata 语义信息，并优先结合 cover 图片真实视觉分析生成结果。")
        st.subheader("模板建议色板")
        if template_analysis.get("palette_source") == "cover":
            st.caption("模板建议色板来自 cover 图片真实主色提取和颜色占比。")
        else:
            st.caption("模板建议色板来自 metadata.json 的 palette 字段；如果为空，则使用内置 fallback 色板。")
        show_color_palette(
            template_analysis["palette"],
            show_proportion=template_analysis.get("palette_source") == "cover",
        )
        if template_analysis.get("cover_analysis"):
            st.subheader("模板 cover 图像分析")
            st.write(build_template_visual_summary(template_analysis))
            st.text(build_histogram_description(template_analysis["cover_analysis"]["style_estimate"]["histogram"]))

    if image_analysis:
        st.subheader("图片基础分析结果")
        image_caption = "参考图片预览"
        if active_mode == "text_search_image" and st.session_state.search_reference_name:
            image_caption = f"搜索参考图预览：{st.session_state.search_reference_name}"
        st.image(image_analysis["image"], caption=image_caption, use_container_width=True)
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
        if active_mode == "text_search_image":
            render_text_search_helper(text_analysis, st.session_state.user_text, show_upload_hint=False)
            if st.session_state.search_reference_name:
                st.caption(f"当前搜索参考图：{st.session_state.search_reference_name}")

        st.subheader("文字风格方向")
        st.caption("文字输入用于提供风格方向和搜索关键词，不直接作为真实色板来源。")
        st.write(f"色温：{text_analysis['color_temperature']}")
        st.write(f"Tint：{text_analysis['tint']}")
        st.write(f"色调：{text_analysis['tone']}")
        st.write(f"明度倾向：{text_analysis['brightness']}")
        st.write(f"对比倾向：{text_analysis['contrast']}")
        st.write(f"氛围关键词：{'、'.join(text_analysis['atmosphere'])}")
        if text_analysis.get("matched_scenes"):
            st.write(f"命中的场景类别：{'、'.join(text_analysis['matched_scenes'])}")
            matched_scene_keywords = []
            for scene_name, keywords in text_analysis.get("matched_keywords", {}).items():
                matched_scene_keywords.append(f"{scene_name}：{'、'.join(keywords)}")
            st.write(f"命中的关键词：{'；'.join(matched_scene_keywords)}")
        else:
            st.write("命中的场景类别：未命中特定场景")
            st.write("命中的关键词：未命中特定场景，当前文字仅提供搜索方向和风格方向")

        with st.expander("查看命中的关键词"):
            show_keyword_matches(text_analysis["matches"])

    if target_style:
        st.subheader("风格估算建议")
        st.caption("以下为方向性估算，不等同于精确修图软件滑块数值。")
        if template_analysis and (image_analysis or text_analysis):
            st.write("当前结果已基于图片/文字分析，向所选模板风格继续调整。")
        elif image_analysis and text_analysis:
            st.write("组合模式中，下方建议以文字描述作为目标方向，图片分析作为原始参考基础。")
        show_style_suggestions(target_style)

    if image_analysis:
        st.subheader("直方图 / 吨调趋势说明")
        st.text(build_histogram_description(image_analysis["style_estimate"]["histogram"]))

    st.subheader("生成的中文风格分析")
    st.text_area("分析结果", value=st.session_state.style_analysis, height=340)

    st.subheader("最终详细提示词")
    st.text_area("可复制 prompt", value=st.session_state.final_prompt, height=480)
    with st.expander("复制友好版 prompt"):
        st.caption("展开后可使用代码块右上角的复制按钮，或直接选中文本复制。")
        st.code(st.session_state.final_prompt, language="text")

    multi_prompts = st.session_state.multi_version_prompts
    if multi_prompts:
        st.subheader("多版本 Prompt 输出")
        tab_names = list(multi_prompts.keys())
        tabs = st.tabs(tab_names)
        for tab, tab_name in zip(tabs, tab_names):
            with tab:
                st.text_area(
                    f"可复制 {tab_name} prompt",
                    value=multi_prompts[tab_name],
                    height=360 if tab_name != "超详细版" else 520,
                    key=f"multi_prompt_{st.session_state.result_signature}_{tab_name}",
                )

    st.subheader("Negative prompt / 避免项")
    st.text_area("可复制 negative prompt", value=st.session_state.negative_prompt, height=160)


def render_template_gallery():
    st.divider()
    st.subheader("模板图库 / 风格灵感区")
    st.write("底部模板图库用于灵感参考。点击模板后，可以生成模板基准提示词，或基于当前分析结果进行二次风格调整。")

    st.markdown(
        """
        <style>
            .template-cover {
                width: 100%;
                height: 210px;
                overflow: hidden;
                border-radius: 10px;
                border: 1px solid rgba(0, 0, 0, 0.12);
                margin-bottom: 12px;
                background: rgba(128, 128, 128, 0.08);
            }
            .template-cover img {
                width: 100%;
                height: 100%;
                object-fit: cover;
                display: block;
            }
            .template-palette {
                display: flex;
                height: 210px;
                overflow: hidden;
                border-radius: 10px;
                margin-bottom: 12px;
                border: 1px solid rgba(0, 0, 0, 0.12);
            }
            .template-color {
                flex: 1;
            }
            .template-card-spacer {
                height: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("如何手动添加参考图"):
        st.write(
            "将图片保存到对应模板文件夹，并命名为 "
            "`cover.jpg`、`cover.png` 或 `cover.webp`，刷新页面后即可显示。"
        )
    render_template_cards("gallery", show_pinterest_button=True)


def render_donate_nav_button(button_key="top_donate_button"):
    if st.button("打赏我", key=button_key):
        st.session_state.donate_page_locked = True
        set_current_page("donate")
        st.rerun()


def render_page_nav(show_home=False, show_donate=True, prefix="page"):
    st.markdown(
        """
        <style>
            div[data-testid="stButton"] > button {
                white-space: nowrap;
            }
            .top-nav-spacer {
                height: 4px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if show_home and show_donate:
        home_column, donate_column, _ = st.columns([0.17, 0.13, 0.70])
        with home_column:
            if st.button("返回首页", key=f"{prefix}_back_home"):
                st.session_state.donate_page_locked = False
                set_current_page("home")
                st.rerun()
        with donate_column:
            render_donate_nav_button(button_key=f"{prefix}_donate")
    elif show_home:
        home_column, _ = st.columns([0.17, 0.83])
        with home_column:
            if st.button("返回首页", key=f"{prefix}_back_home"):
                st.session_state.donate_page_locked = False
                set_current_page("home")
                st.rerun()
    elif show_donate:
        donate_column, _ = st.columns([0.13, 0.87])
        with donate_column:
            render_donate_nav_button(button_key=f"{prefix}_donate")

    st.markdown('<div class="top-nav-spacer"></div>', unsafe_allow_html=True)


def render_home_page():
    render_page_nav(show_home=False, show_donate=True, prefix="home")
    st.markdown(
        """
        <style>
            .home-hero {
                max-width: 1080px;
                margin: 0 auto 28px auto;
                padding: 34px 36px;
                border-radius: 20px;
                color: var(--text-color);
                border: 1px solid rgba(128, 128, 128, 0.25);
                background:
                    linear-gradient(180deg, rgba(127, 127, 127, 0.03), rgba(127, 127, 127, 0.01)),
                    var(--secondary-background-color);
                box-shadow: 0 18px 40px rgba(0, 0, 0, 0.12);
            }
            .home-hero h1 {
                margin: 0 0 12px 0;
                font-size: 42px;
                line-height: 1.1;
                color: var(--text-color);
            }
            .home-hero .hero-subtitle {
                margin: 0 0 14px 0;
                font-size: 18px;
                color: var(--text-color);
                opacity: 0.92;
                line-height: 1.65;
            }
            .home-hero .hero-note {
                margin: 0;
                color: var(--text-color);
                opacity: 0.76;
                line-height: 1.7;
            }
            .mode-section {
                max-width: 1080px;
                margin: 0 auto;
            }
            .mode-entry-card {
                height: 300px;
                padding: 28px 28px 24px 28px;
                border-radius: 18px;
                color: var(--text-color);
                border: 1px solid rgba(128, 128, 128, 0.25);
                background: var(--secondary-background-color);
                display: flex;
                flex-direction: column;
                box-shadow: 0 16px 34px rgba(0, 0, 0, 0.10);
                transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
            }
            .mode-entry-card:hover {
                transform: translateY(-4px);
                border-color: var(--primary-color);
                box-shadow: 0 22px 42px rgba(0, 0, 0, 0.14);
            }
            .mode-entry-card-inner {
                display: flex;
                flex-direction: column;
                height: 100%;
                gap: 16px;
            }
            .mode-entry-card-copy {
                display: flex;
                flex-direction: column;
                flex: 1;
                gap: 12px;
            }
            .mode-entry-card-title {
                min-height: 68px;
                display: flex;
                align-items: flex-start;
            }
            .mode-entry-card h3 {
                margin: 0;
                font-size: 28px;
                line-height: 1.2;
                color: var(--text-color);
            }
            .mode-entry-card-description {
                flex: 1;
                min-height: 96px;
                display: flex;
                align-items: flex-start;
            }
            .mode-entry-card-description p {
                margin: 0;
                color: var(--text-color);
                opacity: 0.8;
                line-height: 1.6;
            }
            .mode-badge {
                display: inline-flex;
                width: fit-content;
                padding: 6px 12px;
                border-radius: 999px;
                background: var(--background-color);
                color: var(--text-color);
                opacity: 0.88;
                font-size: 12px;
                letter-spacing: 0;
                border: 1px solid rgba(128, 128, 128, 0.25);
            }
            .template-preview-section {
                max-width: 1080px;
                margin: 28px auto 0 auto;
                color: var(--text-color);
            }
            .template-preview-section h2 {
                margin-bottom: 8px;
                color: var(--text-color);
            }
            .template-preview-section p {
                color: var(--text-color);
                opacity: 0.76;
                line-height: 1.7;
                margin-top: 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="home-hero">
            <h1>视觉风格提示词实验室</h1>
            <p class="hero-subtitle">上传参考图、搜索灵感图或选择模板，把视觉风格转成可复制的提示词。</p>
            <p class="hero-note">真实色板来自上传图片或模板 cover 图；文字输入用于风格方向和搜索灵感辅助。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("如何使用？", expanded=False):
        st.write("如果你已经有参考图：进入“参考图片上传模式”，上传本地图片，系统会提取真实主色、颜色占比、Lightroom 风格估算，并生成提示词。")
        st.write("如果你只有一个风格想法：进入“文字灵感搜索辅助模式”，输入文字描述，系统会生成搜索关键词。你可以去 Pinterest / Google Images / Bing Images 找参考图，保存后再上传分析。")
        st.write("如果你想直接从风格模板开始：在首页或页面底部的“模板图库 / 风格灵感区”点击模板，系统会读取模板 cover 图和 metadata，生成模板专属色板与提示词。")
        st.write("注意：真实色板主要来自图片分析，包括你上传的参考图或模板 cover 图；文字主要用于风格方向和搜索辅助。")

    left_spacer, image_column, text_column, right_spacer = st.columns([0.12, 1, 1, 0.12])

    with image_column:
        st.markdown(
            """
            <div class="mode-entry-card">
                <div class="mode-entry-card-inner">
                    <div class="mode-entry-card-copy">
                        <div class="mode-badge">本地图片分析</div>
                        <div class="mode-entry-card-title">
                            <h3>参考图片上传模式</h3>
                        </div>
                        <div class="mode-entry-card-description">
                            <p>上传一张本地参考图，直接提取主色、颜色占比、Lightroom 风格估算和完整 prompt。</p>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("进入参考图片上传模式", key="enter_image_mode", use_container_width=True):
            set_current_page("image_mode")
            st.rerun()

    with text_column:
        st.markdown(
            """
            <div class="mode-entry-card">
                <div class="mode-entry-card-inner">
                    <div class="mode-entry-card-copy">
                        <div class="mode-badge">文字灵感辅助</div>
                        <div class="mode-entry-card-title">
                            <h3>文字灵感搜索辅助模式</h3>
                        </div>
                        <div class="mode-entry-card-description">
                            <p>先输入灵感文字，生成英文搜索关键词；再上传你手动保存的参考图，提取真实色板并生成 prompt。</p>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("进入文字灵感搜索辅助模式", key="enter_text_mode", use_container_width=True):
            set_current_page("text_mode")
            st.rerun()

    st.markdown(
        """
        <div class="template-preview-section">
            <h2>模板图库 / 风格灵感区</h2>
            <p>也可以直接从模板开始。模板会读取本地 cover 图片和 metadata，生成模板专属色板与提示词。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <style>
            .template-cover {
                width: 100%;
                height: 210px;
                overflow: hidden;
                border-radius: 10px;
                border: 1px solid rgba(0, 0, 0, 0.12);
                margin-bottom: 12px;
                background: rgba(128, 128, 128, 0.08);
            }
            .template-cover img {
                width: 100%;
                height: 100%;
                object-fit: cover;
                display: block;
            }
            .template-palette {
                display: flex;
                height: 210px;
                overflow: hidden;
                border-radius: 10px;
                margin-bottom: 12px;
                border: 1px solid rgba(0, 0, 0, 0.12);
            }
            .template-color {
                flex: 1;
            }
            .template-card-spacer {
                height: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    render_template_cards(
        "home_preview",
        show_pinterest_button=False,
        button_label="使用此模板",
        navigate_page_on_use="template_mode",
    )


def render_donate_page():
    render_page_nav(show_home=True, show_donate=False, prefix="donate")
    st.title("支持这个小工具继续进化")
    st.write("如果这个小工具帮你节省了时间，或者给了你一点灵感，欢迎用一杯咖啡的方式支持继续打磨。")
    st.caption("收款码图片仅从本地 assets/donate 目录读取，不会联网，也不会上传任何图片。")

    st.markdown(
        """
        <style>
            .donate-hero-card {
                margin-bottom: 20px;
                padding: 20px 22px;
                border-radius: 18px;
                border: 1px solid rgba(128, 128, 128, 0.25);
                background:
                    linear-gradient(180deg, rgba(127, 127, 127, 0.03), rgba(127, 127, 127, 0.01)),
                    var(--secondary-background-color);
                color: var(--text-color);
                box-shadow: 0 16px 34px rgba(0, 0, 0, 0.08);
            }
            .donate-hero-card p {
                margin: 0;
                color: var(--text-color);
                opacity: 0.8;
                line-height: 1.7;
            }
            .donate-qr-card {
                height: 100%;
                padding: 18px;
                border-radius: 18px;
                border: 1px solid rgba(128, 128, 128, 0.25);
                background: var(--secondary-background-color);
                color: var(--text-color);
                box-shadow: 0 12px 28px rgba(0, 0, 0, 0.08);
            }
            .donate-qr-card h3 {
                margin: 0 0 12px 0;
                color: var(--text-color);
            }
            .donate-qr-card p {
                margin: 0;
                color: var(--text-color);
                opacity: 0.78;
                line-height: 1.6;
            }
            .donate-decoration {
                margin-top: 28px;
            }
            .donate-template-cover {
                width: 100%;
                height: 170px;
                overflow: hidden;
                border-radius: 12px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: rgba(127, 127, 127, 0.08);
                margin-bottom: 14px;
            }
            .donate-template-cover img {
                width: 100%;
                height: 100%;
                object-fit: cover;
                display: block;
            }
            .donate-template-palette {
                display: flex;
                height: 170px;
                overflow: hidden;
                border-radius: 12px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                margin-bottom: 14px;
            }
            .donate-template-color {
                flex: 1;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="donate-hero-card">
            <p>你的支持会优先用在模板整理、视觉分析体验打磨和更多摄影工作流细节优化上。谢谢你让这个小工具继续长大。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    donate_columns = st.columns(2)
    donate_items = [
        ("微信", "wechat_pay.jpg", "请将微信收款码保存为 assets/donate/wechat_pay.jpg"),
        ("支付宝", "alipay_pay.jpg", "请将支付宝收款码保存为 assets/donate/alipay_pay.jpg"),
    ]

    for column, (label, filename, placeholder_text) in zip(donate_columns, donate_items):
        with column:
            st.markdown(f'<div class="donate-qr-card"><h3>{label}</h3>', unsafe_allow_html=True)
            qr_path = get_donate_asset_path(filename)
            if qr_path.exists():
                st.image(str(qr_path), use_container_width=True)
            else:
                st.info(placeholder_text)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="donate-decoration"></div>', unsafe_allow_html=True)

    template_items = [
        (name, template)
        for name, template in STYLE_TEMPLATES.items()
        if template is not None
    ][:9]

    for row_start in range(0, len(template_items), 3):
        columns = st.columns(3)
        for column, (template_name, template) in zip(columns, template_items[row_start : row_start + 3]):
            with column:
                cover_path = get_template_cover_path(template)
                display_name = get_template_display_name(template_name)
                display_tags = get_compact_tags(template, max_count=3)

                if cover_path:
                    image_suffix = Path(cover_path).suffix.lower()
                    mime_type = "image/png" if image_suffix == ".png" else "image/webp" if image_suffix == ".webp" else "image/jpeg"
                    encoded_image = base64.b64encode(Path(cover_path).read_bytes()).decode("utf-8")
                    st.markdown(
                        f"""
                        <div class="donate-template-cover">
                            <img src="data:{mime_type};base64,{encoded_image}" alt="{template['name']}">
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    palette_html = "".join(
                        f'<div class="donate-template-color" style="background:{hex_value};"></div>'
                        for hex_value in template["palette"]
                    )
                    st.markdown(f'<div class="donate-template-palette">{palette_html}</div>', unsafe_allow_html=True)
    st.session_state.donate_page_locked = False


def render_image_mode_page():
    render_page_nav(show_home=True, show_donate=True, prefix="image_mode")
    st.title("参考图片上传模式")
    st.write("上传一张参考图片，生成本地分析结果和提示词。")

    uploaded_file = st.file_uploader(
        "上传参考图片",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_mode_uploaded_file",
    )
    generate_button = st.button("生成分析", type="primary", key="generate_image_mode")

    if generate_button:
        if uploaded_file is None:
            st.warning("请先上传一张参考图片。")
        else:
            image_analysis = analyze_image(uploaded_file)
            save_analysis_result(
                "image_only",
                image_analysis,
                None,
                None,
                "",
            )

    if st.session_state.has_analysis:
        render_analysis_results(allowed_modes={"image_only", "template_only"})

    render_template_gallery()


def render_text_mode_page():
    render_page_nav(show_home=True, show_donate=True, prefix="text_mode")
    st.title("文字灵感搜索辅助模式")
    st.write("先输入灵感文字，生成搜索关键词；再上传你手动保存的搜索参考图，提取真实色板和 prompt。")

    text_description = st.text_area(
        "输入文字风格描述",
        placeholder="例如：蒸汽波猫、贵州雨后苗寨、废土婚礼、赛博寺庙",
        height=120,
        key="text_mode_description",
    )
    generate_button = st.button("生成分析", type="primary", key="generate_text_mode")

    if generate_button:
        cleaned_text = text_description.strip()
        if not cleaned_text:
            st.warning("请先输入一段文字描述。")
        else:
            text_analysis = infer_text_style(cleaned_text)
            save_analysis_result(
                "text_only",
                None,
                text_analysis,
                None,
                cleaned_text,
            )

    if st.session_state.has_analysis:
        render_analysis_results(allowed_modes={"text_only", "template_only"})

    st.divider()
    st.subheader("上传搜索参考图")
    st.caption("从 Pinterest、Google Images 或 Bing Images 中手动保存一张参考图，再上传到这里进行本地分析。")

    search_reference_file = st.file_uploader(
        "上传搜索参考图（先从浏览器保存，再上传）",
        type=["jpg", "jpeg", "png", "webp"],
        key="text_mode_search_reference_file",
    )
    analyze_search_reference_button = st.button("使用搜索参考图生成真实分析", type="primary", key="analyze_search_reference")

    if analyze_search_reference_button:
        cleaned_text = text_description.strip()
        if not cleaned_text:
            st.warning("请先输入一段文字描述，再上传搜索参考图。")
        elif search_reference_file is None:
            st.warning("请先上传一张搜索参考图。")
        else:
            image_analysis = analyze_image(search_reference_file)
            text_analysis = infer_text_style(cleaned_text)
            save_analysis_result(
                "text_search_image",
                image_analysis,
                text_analysis,
                None,
                cleaned_text,
                search_reference_name=search_reference_file.name,
            )
            st.rerun()

    if st.session_state.has_analysis:
        render_analysis_results(allowed_modes={"text_search_image"})

    render_template_gallery()


def render_template_mode_page():
    render_page_nav(show_home=True, show_donate=True, prefix="template_mode")
    st.title("模板模式")
    st.write("当前结果仅基于模板 cover 图片和 metadata 生成，不读取首页或其他页面的图片与文字输入。")

    if st.session_state.has_analysis:
        render_analysis_results(allowed_modes={"template_only"})

    render_template_gallery()


enrich_style_templates()
initialize_session_state()

current_page = st.session_state.current_page

if current_page == "donate" and not st.session_state.get("donate_page_locked", False):
    set_current_page("home")
    current_page = "home"

if current_page == "home":
    render_home_page()
elif current_page == "image_mode":
    render_image_mode_page()
elif current_page == "text_mode":
    render_text_mode_page()
elif current_page == "template_mode":
    render_template_mode_page()
elif current_page == "donate":
    render_donate_page()
else:
    set_current_page("home")
    st.rerun()
