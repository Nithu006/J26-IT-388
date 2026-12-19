import base64
import hashlib
import html
import json

from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"
IMAGE_DIR = DATA_DIR / "images"
FONT_DIR = ROOT_DIR / "assets" / "fonts"

METADATA_PATH = DATA_DIR / "screenshot_metadata.jsonl"

WIDTH = 720
HEIGHT = 960

FONT_FILES = {
    "si": "NotoSansSinhala-Regular.ttf",
    "ta": "NotoSansTamil-Regular.ttf",
    "en": "NotoSans-Regular.ttf"
}

FONT_FAMILIES = {
    "si": "SinhalaFont",
    "ta": "TamilFont",
    "en": "EnglishFont"
}


# =========================================================
# ENVIRONMENT VALIDATION
# =========================================================

def validate_environment():

    for language, filename in FONT_FILES.items():

        font_path = FONT_DIR / filename

        if not font_path.is_file():
            raise FileNotFoundError(
                f"Missing {language} font: {font_path}"
            )

    (IMAGE_DIR / "screenshots").mkdir(
        parents=True,
        exist_ok=True
    )

    (IMAGE_DIR / "visual").mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# FONT CONFIGURATION
# =========================================================

def build_font_css():

    rules = []

    for language, filename in FONT_FILES.items():

        font_path = FONT_DIR / filename

        encoded_font = base64.b64encode(
            font_path.read_bytes()
        ).decode("ascii")

        family = FONT_FAMILIES[language]

        rules.append(f"""
            @font-face {{
                font-family: '{family}';
                src: url(data:font/ttf;base64,{encoded_font})
                     format('truetype');
                font-display: block;
            }}
        """)

    return "\n".join(rules)


# =========================================================
# HTML TEXT ANNOTATION UTILITY
# =========================================================

def annotated_text(
    text,
    language="en",
    role="content",
    class_name=""
):

    safe_text = html.escape(text)

    return f"""
        <div
            class="annotated {class_name}"
            data-language="{language}"
            data-role="{role}"
            lang="{language}"
        >{safe_text}</div>
    """


# =========================================================
# COMMON HTML TEMPLATE
# =========================================================

def build_html(body_content, font_css, background):

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>

        <meta charset="UTF-8">

        <style>

            {font_css}

            * {{
                box-sizing: border-box;
            }}

            html, body {{
                margin: 0;
                width: {WIDTH}px;
                height: {HEIGHT}px;
            }}

            body {{
                background: {background};
                font-family: 'EnglishFont', sans-serif;
                color: #202020;
            }}

            [lang="si"] {{
                font-family: 'SinhalaFont', sans-serif;
            }}

            [lang="ta"] {{
                font-family: 'TamilFont', sans-serif;
            }}

            [lang="en"] {{
                font-family: 'EnglishFont', sans-serif;
            }}

            .header {{
                height: 110px;
                padding: 30px;
                display: flex;
                align-items: center;
                color: white;
                font-size: 34px;
            }}

            .chat-container {{
                padding: 40px 25px;
                display: flex;
                flex-direction: column;
                gap: 25px;
            }}

            .bubble {{
                width: fit-content;
                max-width: 620px;
                padding: 24px;
                border-radius: 22px;
                font-size: 34px;
                line-height: 1.7;
                overflow-wrap: break-word;
            }}

            .outgoing {{
                background: #dcf8c6;
                align-self: flex-end;
            }}

            .incoming {{
                background: #ffffff;
                align-self: flex-start;
            }}

            .post-card {{
                margin: 35px 25px;
                background: white;
                border-radius: 20px;
                padding: 30px;
            }}

            .author-row {{
                display: flex;
                align-items: center;
                gap: 20px;
                margin-bottom: 35px;
            }}

            .avatar {{
                width: 65px;
                height: 65px;
                background: #cbd5e1;
                border-radius: 50%;
            }}

            .author {{
                font-size: 28px;
            }}

            .post-content {{
                font-size: 34px;
                line-height: 1.8;
                min-height: 200px;
                overflow-wrap: break-word;
            }}

            .post-actions {{
                border-top: 2px solid #e5e7eb;
                margin-top: 30px;
                padding-top: 25px;
                font-size: 26px;
                color: #64748b;
            }}

            .watermark {{
                position: absolute;
                bottom: 25px;
                left: 25px;
                font-size: 22px;
                color: #64748b;
            }}

            .annotated {{
                white-space: pre-wrap;
            }}

        </style>

    </head>

    <body>

        {body_content}

    </body>
    </html>
    """


# =========================================================
# IMAGE INTEGRITY UTILITIES
# =========================================================

def calculate_sha256(file_path):

    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def get_image_details(relative_path):

    file_path = DATA_DIR / relative_path

    with Image.open(file_path) as image:

        width, height = image.size
        image_format = image.format

    return {
        "image_path": relative_path.as_posix(),
        "width": width,
        "height": height,
        "format": image_format,
        "sha256": calculate_sha256(file_path)
    }


# =========================================================
# COMMON METADATA BUILDER
# =========================================================

def build_metadata(
    image_id,
    observation_id,
    participant_id,
    platform,
    image_type,
    language,
    image_details,
    text_regions,
    visual_annotations
):

    return {
        "image_id": image_id,
        "observation_id": observation_id,
        "participant_id": participant_id,
        "source_platform": platform,
        "image_type": image_type,
        "language": language,

        **image_details,

        "ocr_ground_truth": "\n".join(
            region["rendered_text"]
            for region in text_regions
        ),

        "text_regions": text_regions,
        "visual_annotations": visual_annotations,

        "privacy_status": "synthetic",
        "annotation_status": "synthetic",
        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# BROWSER-BASED TEXT REGION EXTRACTION
# =========================================================

def extract_text_regions(page):

    return page.locator(".annotated").evaluate_all("""
        elements => elements.map(element => {

            const range = document.createRange();

            range.selectNodeContents(element);

            const rect = range.getBoundingClientRect();

            const text = element.textContent.trim();

            return {

                text: text,

                rendered_text: text,

                language: element.dataset.language,

                role: element.dataset.role,

                bbox: [
                    Math.floor(rect.left),
                    Math.floor(rect.top),
                    Math.ceil(rect.right),
                    Math.ceil(rect.bottom)
                ]
            };
        })
    """)


# =========================================================
# BROWSER SCREENSHOT GENERATION
# =========================================================

def render_screenshot(
    browser,
    html_content,
    image_id
):

    relative_path = (
        Path("images/screenshots") / f"{image_id}.png"
    )

    output_path = DATA_DIR / relative_path

    page = browser.new_page(
        viewport={
            "width": WIDTH,
            "height": HEIGHT
        },
        device_scale_factor=1
    )

    try:

        page.set_content(
            html_content,
            wait_until="load"
        )

        # Explicitly load all configured font families.

        page.evaluate("""
            async () => {

                await Promise.all([
                    document.fonts.load(
                        '34px SinhalaFont'
                    ),
                    document.fonts.load(
                        '34px TamilFont'
                    ),
                    document.fonts.load(
                        '34px EnglishFont'
                    )
                ]);

                await document.fonts.ready;
            }
        """)

        font_status = page.evaluate("""
            () => Array.from(document.fonts).every(
                font => font.status === "loaded"
            )
        """)

        if not font_status:
            raise RuntimeError(
                f"{image_id}: Font loading failed."
            )

        text_regions = extract_text_regions(page)

        # Detect text extending outside the screenshot.

        for region in text_regions:

            x1, y1, x2, y2 = region["bbox"]

            if not (
                0 <= x1 < x2 <= WIDTH
                and
                0 <= y1 < y2 <= HEIGHT
            ):

                raise ValueError(
                    f"{image_id}: Text region outside image."
                )

        page.screenshot(
            path=str(output_path),
            full_page=False,
            animations="disabled"
        )

    finally:

        page.close()

    return (
        get_image_details(relative_path),
        text_regions
    )


# =========================================================
# WHATSAPP-STYLE SCREENSHOT GENERATOR
# =========================================================

def create_chat_screenshot(
    browser,
    font_css,
    image_id,
    observation_id,
    participant_id,
    language,
    messages
):

    header = annotated_text(
        "Demo conversation",
        "en",
        "interface"
    )

    bubbles = []

    for index, message in enumerate(messages):

        bubble_class = (
            "outgoing"
            if index % 2 == 0
            else "incoming"
        )

        content = annotated_text(
            message,
            language,
            "content"
        )

        bubbles.append(f"""
            <div class="bubble {bubble_class}">
                {content}
            </div>
        """)

    watermark = annotated_text(
        "SYNTHETIC RESEARCH SAMPLE",
        "en",
        "watermark",
        "watermark"
    )

    body = f"""
        <div class="header"
             style="background: #075e54;">
            {header}
        </div>

        <div class="chat-container">
            {"".join(bubbles)}
        </div>

        {watermark}
    """

    html_content = build_html(
        body,
        font_css,
        "#efeae2"
    )

    image_details, text_regions = render_screenshot(
        browser,
        html_content,
        image_id
    )

    return build_metadata(
        image_id=image_id,
        observation_id=observation_id,
        participant_id=participant_id,
        platform="whatsapp",
        image_type="screenshot",
        language=language,
        image_details=image_details,
        text_regions=text_regions,
        visual_annotations=[]
    )


# =========================================================
# FACEBOOK-STYLE SCREENSHOT GENERATOR
# =========================================================

def create_facebook_screenshot(browser, font_css):

    header = annotated_text(
        "Demo social post",
        "en",
        "interface"
    )

    author = annotated_text(
        "Demo author",
        "en",
        "interface",
        "author"
    )

    content = annotated_text(
        "வேலைப்பளு காரணமாக மிகவும் சோர்வாக இருக்கிறேன்.",
        "ta",
        "content",
        "post-content"
    )

    actions = annotated_text(
        "Like     Comment     Share",
        "en",
        "interface",
        "post-actions"
    )

    watermark = annotated_text(
        "SYNTHETIC RESEARCH SAMPLE",
        "en",
        "watermark",
        "watermark"
    )

    body = f"""
        <div class="header"
             style="background: #1877f2;">
            {header}
        </div>

        <div class="post-card">

            <div class="author-row">

                <div class="avatar"></div>

                {author}

            </div>

            {content}

            {actions}

        </div>

        {watermark}
    """

    html_content = build_html(
        body,
        font_css,
        "#f0f2f5"
    )

    image_details, text_regions = render_screenshot(
        browser,
        html_content,
        "IMG002"
    )

    return build_metadata(
        image_id="IMG002",
        observation_id="OBS006",
        participant_id="P002",
        platform="facebook",
        image_type="screenshot",
        language="ta",
        image_details=image_details,
        text_regions=text_regions,
        visual_annotations=[]
    )


# =========================================================
# VISUAL-ONLY IMAGE GENERATOR
# =========================================================

def create_visual_image():

    image = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        "#c4dce5"
    )

    draw = ImageDraw.Draw(image)

    # Ground

    draw.rectangle(
        (0, 480, WIDTH, HEIGHT),
        fill="#94b48b"
    )

    # Sun

    draw.ellipse(
        (560, 60, 650, 150),
        fill="#f7dda0"
    )

    # Walking path

    draw.polygon(
        [
            (250, 960),
            (340, 480),
            (390, 480),
            (580, 960)
        ],
        fill="#d4c8ad"
    )

    # Left tree

    draw.rectangle(
        (105, 240, 145, 590),
        fill="#79604b"
    )

    draw.ellipse(
        (20, 100, 230, 360),
        fill="#517f58"
    )

    # Right tree

    draw.rectangle(
        (565, 260, 605, 570),
        fill="#79604b"
    )

    draw.ellipse(
        (475, 125, 695, 385),
        fill="#608e60"
    )

    # Park bench

    draw.rounded_rectangle(
        (230, 590, 510, 630),
        radius=8,
        fill="#785941"
    )

    draw.rounded_rectangle(
        (230, 660, 510, 690),
        radius=8,
        fill="#785941"
    )

    draw.line(
        (255, 630, 255, 750),
        fill="#454545",
        width=14
    )

    draw.line(
        (485, 630, 485, 750),
        fill="#454545",
        width=14
    )

    visual_annotations = [

        {
            "label": "tree",
            "bbox": [20, 100, 231, 591]
        },

        {
            "label": "tree",
            "bbox": [475, 125, 696, 571]
        },

        {
            "label": "sun",
            "bbox": [560, 60, 651, 151]
        },

        {
            "label": "park_bench",
            "bbox": [230, 590, 511, 758]
        },

        {
            "label": "path",
            "bbox": [250, 480, 581, 960]
        }
    ]

    relative_path = Path(
        "images/visual/IMG004.png"
    )

    image.save(
        DATA_DIR / relative_path,
        format="PNG"
    )

    image_details = get_image_details(
        relative_path
    )

    return build_metadata(
        image_id="IMG004",
        observation_id="OBS010",
        participant_id="P004",
        platform="instagram",
        image_type="visual",
        language="und",
        image_details=image_details,
        text_regions=[],
        visual_annotations=visual_annotations
    )


# =========================================================
# MAIN GENERATION PIPELINE
# =========================================================

def main():

    print("=" * 50)
    print("C4 - SYNTHETIC IMAGE DATASET GENERATION")
    print("=" * 50)

    validate_environment()

    font_css = build_font_css()

    records = []

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=True
        )

        try:

            records.append(
                create_chat_screenshot(
                    browser=browser,
                    font_css=font_css,
                    image_id="IMG001",
                    observation_id="OBS002",
                    participant_id="P001",
                    language="si",
                    messages=[
                        "මේ දවස්වල හරියට නින්ද යන්නේ නැහැ.",
                        "විභාග ගැන හිතද්දී බයක් දැනෙනවා."
                    ]
                )
            )

            records.append(
                create_facebook_screenshot(
                    browser,
                    font_css
                )
            )

            records.append(
                create_chat_screenshot(
                    browser=browser,
                    font_css=font_css,
                    image_id="IMG003",
                    observation_id="OBS008",
                    participant_id="P003",
                    language="en",
                    messages=[
                        "I enjoyed spending time with my friends today."
                    ]
                )
            )

        finally:

            browser.close()

    records.append(
        create_visual_image()
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nGENERATION COMPLETED")

    for record in records:

        print(
            f"  {record['image_id']}: "
            f"{record['image_path']}"
        )

    print(f"\nTotal images: {len(records)}")

    print(
        f"Metadata file: "
        f"{METADATA_PATH.relative_to(ROOT_DIR)}"
    )

    print("\nRendering engines:")

    print("  Screenshots: Playwright + Chromium")
    print("  Visual images: Pillow")


if __name__ == "__main__":

    main()