"""
Tạo một số ảnh mẫu (biển chỉ dẫn, bảng hiệu, hoá đơn bán lẻ) lưu vào thư mục samples/
để tiện test nhanh trên giao diện Streamlit.
"""

import os
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont


def _get_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    mono_candidates = [
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    sans_candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    pool = mono_candidates if mono else sans_candidates
    for p in pool + sans_candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def generate_demo_samples(out_dir: str | Path = "samples") -> List[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 1. Biển chỉ dẫn giao thông
    img1 = Image.new("RGB", (760, 520), (195, 212, 228))
    d1 = ImageDraw.Draw(img1)
    d1.rounded_rectangle([45, 35, 715, 485], radius=16, fill=(246, 248, 250), outline=(25, 35, 45), width=6)
    d1.text((255, 65), "Town Centre", fill=(20, 25, 30), font=_get_font(38))
    d1.text((90, 145), "Clacton  A 133", fill=(20, 25, 30), font=_get_font(34))
    d1.rectangle([360, 130, 384, 430], fill=(22, 26, 30))
    d1.rectangle([235, 260, 515, 282], fill=(22, 26, 30))
    d1.text((85, 225), "Ipswich", fill=(20, 25, 30), font=_get_font(33))
    d1.text((85, 295), "Yarmouth", fill=(20, 25, 30), font=_get_font(33))
    d1.text((435, 225), "London", fill=(20, 25, 30), font=_get_font(33))
    d1.text((435, 295), "Chelmsford", fill=(20, 25, 30), font=_get_font(33))
    d1.rounded_rectangle([435, 345, 545, 390], radius=6, fill=(24, 98, 56))
    d1.text((452, 352), "A 12", fill=(238, 205, 50), font=_get_font(30))
    d1.text((85, 375), "Harwich", fill=(20, 25, 30), font=_get_font(33))
    d1.rounded_rectangle([85, 420, 205, 465], radius=6, fill=(24, 98, 56))
    d1.text((102, 427), "A 120", fill=(238, 205, 50), font=_get_font(30))
    p1 = out / "01_uk_road_sign.jpg"
    img1.save(p1, quality=95)
    created.append(p1)

    # 2. Bảng hiệu cửa hàng / ngân hàng
    img2 = Image.new("RGB", (760, 420), (42, 46, 54))
    d2 = ImageDraw.Draw(img2)
    d2.rounded_rectangle([40, 45, 720, 375], radius=10, fill=(248, 249, 251), outline=(180, 185, 195), width=4)
    d2.text((85, 105), "HSBC", fill=(22, 24, 28), font=_get_font(92))
    # Red hexagon emblem
    d2.polygon([(475, 160), (525, 115), (585, 115), (635, 160), (585, 205), (525, 205)], fill=(205, 28, 36))
    d2.polygon([(525, 115), (585, 115), (555, 160)], fill=(248, 249, 251))
    d2.polygon([(525, 205), (585, 205), (555, 160)], fill=(248, 249, 251))
    d2.text((88, 265), "The  world's  local  bank", fill=(25, 28, 34), font=_get_font(44))
    p2 = out / "02_storefront_hsbc.jpg"
    img2.save(p2, quality=95)
    created.append(p2)

    # 3. Logo & nhãn thiết bị
    img3 = Image.new("RGB", (760, 460), (22, 24, 30))
    d3 = ImageDraw.Draw(img3)
    d3.rounded_rectangle([55, 40, 705, 225], radius=12, fill=(15, 17, 22), outline=(215, 38, 38), width=4)
    d3.polygon([(140, 72), (620, 56), (480, 84)], fill=(215, 38, 38))
    d3.text((135, 92), "CARLING", fill=(246, 247, 250), font=_get_font(84))
    d3.polygon([(140, 195), (620, 208), (280, 182)], fill=(215, 38, 38))

    d3.rounded_rectangle([55, 255, 705, 420], radius=14, fill=(234, 232, 222), outline=(180, 176, 165), width=3)
    d3.text((455, 280), "SAMSUNG", fill=(45, 115, 65), font=_get_font(38))
    d3.text((95, 355), "POCKET FLASH", fill=(35, 110, 55), font=_get_font(34))
    d3.text((415, 358), "DIGITAL LIFE", fill=(60, 120, 65), font=_get_font(28))
    p3 = out / "03_brand_plaque_carling.jpg"
    img3.save(p3, quality=95)
    created.append(p3)

    # 4. Hoá đơn quán cà phê
    img4 = Image.new("RGB", (620, 820), (226, 223, 216))
    d4 = ImageDraw.Draw(img4)
    d4.rectangle([65, 35, 555, 785], fill=(252, 251, 247), outline=(195, 192, 184), width=2)
    f_title = _get_font(28, mono=True)
    f_body = _get_font(21, mono=True)
    f_bold = _get_font(24, mono=True)

    receipt_lines: List[Tuple[int, str, ImageFont.ImageFont]] = [
        (65, "CYBERSOFT COFFEE HOUSE", f_title),
        (108, "112 Cao Thang, District 3, HCMC", f_body),
        (140, "Tel: 0909-123-456", f_body),
        (176, "Date: 10/12/2026   Order: #2048", f_body),
        (212, "--------------------------------", f_body),
        (252, "Espresso Double          $4.50", f_body),
        (294, "Matcha Oat Latte         $5.25", f_body),
        (336, "Almond Croissant         $3.75", f_body),
        (378, "Cold Brew Bottle         $6.00", f_body),
        (420, "--------------------------------", f_body),
        (462, "Subtotal                $19.50", f_body),
        (502, "VAT Tax 8%               $1.56", f_body),
        (552, "TOTAL                   $21.06", f_bold),
        (602, "Cash                    $25.00", f_body),
        (640, "Change                   $3.94", f_body),
        (705, "THANK YOU - SEE YOU AGAIN!", f_body),
    ]
    for y_pos, txt, fnt in receipt_lines:
        d4.text((95, y_pos), txt, fill=(28, 28, 32), font=fnt)

    p4 = out / "04_coffee_receipt.jpg"
    img4.save(p4, quality=95)
    created.append(p4)

    # 5. Hoá đơn siêu thị
    img5 = Image.new("RGB", (620, 780), (220, 224, 228))
    d5 = ImageDraw.Draw(img5)
    d5.rectangle([60, 35, 560, 745], fill=(250, 252, 252), outline=(185, 190, 196), width=2)
    inv_lines: List[Tuple[int, str, ImageFont.ImageFont]] = [
        (65, "SAIGON FRESH MARKET", f_title),
        (108, "45 Nguyen Hue, District 1", f_body),
        (140, "Phone: 028-3822-8899", f_body),
        (175, "Date: 11/12/2026   Cashier: Minh", f_body),
        (210, "================================", f_body),
        (250, "Organic Milk 1L          $3.40", f_body),
        (292, "Australian Beef 500g    $14.90", f_body),
        (334, "Fuji Apples 1kg          $5.80", f_body),
        (376, "Olive Oil Extra          $12.50", f_body),
        (418, "Sourdough Bread          $4.20", f_body),
        (460, "================================", f_body),
        (505, "Subtotal                $40.80", f_body),
        (545, "Tax                      $2.00", f_body),
        (595, "GRAND TOTAL             $42.80", f_bold),
        (665, "Paid via Visa Card **** 4821", f_body),
    ]
    for y_pos, txt, fnt in inv_lines:
        d5.text((92, y_pos), txt, fill=(22, 26, 32), font=fnt)

    p5 = out / "05_supermarket_invoice.jpg"
    img5.save(p5, quality=95)
    created.append(p5)

    return created


if __name__ == "__main__":
    paths = generate_demo_samples("samples")
    print(f"Generated {len(paths)} demo sample images:")
    for p in paths:
        print(" -", p)
