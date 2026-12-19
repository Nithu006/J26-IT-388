import base64

from pathlib import Path
from playwright.sync_api import sync_playwright


ROOT_DIR = Path(__file__).resolve().parents[2]

FONT_DIR = ROOT_DIR / "assets" / "fonts"

OUTPUT_DIR = ROOT_DIR / "data" / "synthetic" / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def encode_font(filename):

    font_path = FONT_DIR / filename

    if not font_path.is_file():
        raise FileNotFoundError(
            f"Font not found: {font_path}"
        )

    return base64.b64encode(
        font_path.read_bytes()
    ).decode("ascii")


sinhala_font = encode_font(
    "NotoSansSinhala-Regular.ttf"
)

tamil_font = encode_font(
    "NotoSansTamil-Regular.ttf"
)

english_font = encode_font(
    "NotoSans-Regular.ttf"
)


HTML_CONTENT = f"""
<!DOCTYPE html>
<html lang="en">
<head>

    <meta charset="UTF-8">

    <style>

        @font-face {{
            font-family: 'SinhalaFont';
            src: url(data:font/ttf;base64,{sinhala_font})
                 format('truetype');
        }}

        @font-face {{
            font-family: 'TamilFont';
            src: url(data:font/ttf;base64,{tamil_font})
                 format('truetype');
        }}

        @font-face {{
            font-family: 'EnglishFont';
            src: url(data:font/ttf;base64,{english_font})
                 format('truetype');
        }}

        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            padding: 30px;
            background: #f1f5f9;
            color: #1e293b;
            font-family: 'EnglishFont', sans-serif;
        }}

        h1 {{
            font-size: 25px;
            margin-bottom: 30px;
        }}

        .card {{
            background: white;
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
        }}

        .label {{
            font-size: 16px;
            color: #64748b;
            margin-bottom: 15px;
        }}

        .sinhala {{
            font-family: 'SinhalaFont', sans-serif;
            font-size: 28px;
            line-height: 1.8;
        }}

        .tamil {{
            font-family: 'TamilFont', sans-serif;
            font-size: 28px;
            line-height: 1.8;
        }}

        .english {{
            font-family: 'EnglishFont', sans-serif;
            font-size: 28px;
            line-height: 1.8;
        }}

    </style>

</head>

<body>

    <h1>Multilingual Rendering Test</h1>

    <div class="card">
        <div class="label">Sinhala</div>

        <div class="sinhala" lang="si">
            මේ දවස්වල හරියට නින්ද යන්නේ නැහැ.
            විභාග ගැන හිතද්දී බයක් දැනෙනවා.
        </div>
    </div>

    <div class="card">
        <div class="label">Tamil</div>

        <div class="tamil" lang="ta">
            வேலைப்பளு காரணமாக மிகவும்
            சோர்வாக இருக்கிறேன்.
        </div>
    </div>

    <div class="card">
        <div class="label">English</div>

        <div class="english" lang="en">
            I enjoyed spending time with my friends today.
        </div>
    </div>

</body>
</html>
"""


def main():

    print("=" * 50)
    print("C4 - MULTILINGUAL RENDERING TEST")
    print("=" * 50)

    output_path = OUTPUT_DIR / "rendering_test.png"

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=True
        )

        page = browser.new_page(
            viewport={
                "width": 720,
                "height": 960
            },
            device_scale_factor=1
        )

        page.set_content(
            HTML_CONTENT,
            wait_until="load"
        )

        page.evaluate(
            "() => document.fonts.ready"
        )

        font_status = page.evaluate("""
            () => ({
                sinhala: document.fonts.check(
                    '28px SinhalaFont'
                ),
                tamil: document.fonts.check(
                    '28px TamilFont'
                ),
                english: document.fonts.check(
                    '28px EnglishFont'
                )
            })
        """)

        print("\nFont loading status:")

        for language, status in font_status.items():

            print(f"  {language}: {status}")

        if not all(font_status.values()):

            browser.close()

            raise RuntimeError(
                "One or more multilingual fonts failed to load."
            )

        page.screenshot(
            path=str(output_path),
            full_page=True
        )

        browser.close()

    print("\nRENDERING TEST COMPLETED")

    print(
        f"Output: {output_path.relative_to(ROOT_DIR)}"
    )


if __name__ == "__main__":

    main()