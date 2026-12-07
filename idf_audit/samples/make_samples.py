"""Four sample applications in IDF's ai-package format, for trying the audit
without real data: a certification and a program, each once to be accepted
and once to be rejected. Every name, place and picture here is invented.

    .venv/Scripts/python.exe samples/make_samples.py
    .venv/Scripts/python.exe scripts/audit.py samples/certification_accept/package.json --files samples/certification_accept

certification_accept   the photos show their requirements, were taken at the campus a day before submission
certification_reject   the "Safe Exercise Area" photo is a car park, and its GPS is in Bengaluru, not Hyderabad
program_accept         the banner prints the title, dates, venue and organiser; the photos show the event
program_reject         the photos are a car park and a restaurant menu: nothing of the program
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

#: The campus, as the institution marked it, and where the app says the photos were taken (about 25 m apart).
CAMPUS = (17.4437, 78.3770)
DECLARED = (17.4435, 78.3772)
#: Where the "reject" photo was really taken: Bengaluru, about 500 km away.
ELSEWHERE = (12.9716, 77.5946)
SUBMITTED = "2026-12-05 11:00:00"


# ---------------------------------------------------------------- drawing

def font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        for folder in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
            try:
                return ImageFont.truetype(f"{folder}/{name}", size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def regular(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        for folder in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
            try:
                return ImageFont.truetype(f"{folder}/{name}", size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def person(d: ImageDraw.ImageDraw, x: int, y: int, h: int, colour=(40, 40, 40), arms_up=False) -> None:
    """A stick figure standing at (x, y) - its feet - `h` pixels tall."""
    head = h // 7
    d.ellipse((x - head, y - h, x + head, y - h + 2 * head), fill=colour)
    neck, hip = y - h + 2 * head, y - h // 2
    d.line((x, neck, x, hip), fill=colour, width=max(3, h // 25))
    d.line((x, hip, x - h // 6, y), fill=colour, width=max(3, h // 25))
    d.line((x, hip, x + h // 6, y), fill=colour, width=max(3, h // 25))
    if arms_up:
        d.line((x, neck + head, x - h // 5, neck - head), fill=colour, width=max(3, h // 25))
        d.line((x, neck + head, x + h // 5, neck - head), fill=colour, width=max(3, h // 25))
    else:
        d.line((x, neck + head, x - h // 5, hip), fill=colour, width=max(3, h // 25))
        d.line((x, neck + head, x + h // 5, hip), fill=colour, width=max(3, h // 25))


def gym() -> Image.Image:
    img = Image.new("RGB", (1600, 1000), (236, 236, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 560, 1600, 1000), fill=(70, 70, 80))                      # rubber floor
    d.rectangle((0, 0, 1600, 70), fill=(250, 250, 250))
    for x in range(100, 1600, 300):                                          # ceiling lights
        d.rectangle((x, 20, x + 160, 40), fill=(255, 255, 210))
    d.rectangle((500, 110, 1120, 210), fill="white", outline="black", width=6)
    d.text((540, 130), "FITNESS CENTER", fill=(20, 20, 20), font=font(60))
    d.rectangle((60, 240, 520, 540), fill=(200, 215, 230), outline=(120, 120, 120), width=6)   # mirror
    for i, x in enumerate((90, 400, 710)):                                   # treadmills
        d.polygon([(x, 900), (x + 250, 900), (x + 230, 860), (x + 20, 860)], fill=(25, 25, 25))
        d.rectangle((x + 20, 840, x + 230, 862), fill=(60, 60, 60))
        d.line((x + 200, 860, x + 230, 640), fill=(30, 30, 30), width=12)
        d.rectangle((x + 170, 600, x + 280, 650), fill=(40, 40, 40))
        d.rectangle((x + 185, 610, x + 265, 635), fill=(90, 200, 255))
    d.rectangle((1080, 640, 1520, 660), fill=(90, 90, 90))                   # dumbbell rack
    d.rectangle((1080, 760, 1520, 780), fill=(90, 90, 90))
    for x in range(1100, 1500, 70):
        for y in (620, 740):
            d.rectangle((x, y, x + 14, y + 30), fill=(20, 20, 20))
            d.rectangle((x + 14, y + 10, x + 40, y + 20), fill=(150, 150, 150))
            d.rectangle((x + 40, y, x + 54, y + 30), fill=(20, 20, 20))
    for x in (1090, 1300):                                                   # yoga mats
        d.rectangle((x, 880, x + 180, 960), fill=(60, 150, 120))
    person(d, 1380, 560, 300, arms_up=True)
    return img


def stairs_poster() -> Image.Image:
    img = Image.new("RGB", (1600, 1100), (225, 220, 210))
    d = ImageDraw.Draw(img)
    for i in range(9):                                                       # a staircase rising to the right
        y = 1050 - i * 95
        x = 700 + i * 95
        d.rectangle((x, y - 95, 1600, y), fill=(180 - i * 6, 170 - i * 6, 160 - i * 6), outline=(90, 90, 90), width=3)
    d.line((700, 900, 1550, 140), fill=(120, 80, 40), width=14)              # handrail
    d.rectangle((120, 160, 620, 820), fill=(255, 140, 0), outline="black", width=8)
    for i, line in enumerate(("TAKE THE", "STAIRS!", "", "WALK 10,000", "STEPS A DAY")):
        d.text((160, 220 + i * 105), line, fill="white" if i < 2 else (30, 30, 30), font=font(70 if i < 2 else 52))
    d.text((160, 740), "Example Digital Campus", fill=(30, 30, 30), font=regular(34))
    return img


def badminton_hall() -> Image.Image:
    img = Image.new("RGB", (1600, 1000), (200, 205, 215))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 380, 1600, 1000), fill=(30, 110, 70))                    # court floor
    d.polygon([(380, 420), (1220, 420), (1520, 980), (80, 980)], outline="white", width=8)
    d.line((800, 420, 800, 980), fill="white", width=5)
    d.line((300, 560, 1300, 560), fill="white", width=5)
    d.line((180, 820, 1420, 820), fill="white", width=5)
    d.line((230, 690, 1370, 690), fill=(240, 240, 240), width=3)             # net
    for x in range(230, 1371, 28):
        d.line((x, 610, x, 690), fill=(230, 230, 230), width=1)
    d.line((230, 610, 1370, 610), fill="white", width=6)
    d.line((230, 600, 230, 700), fill=(40, 40, 40), width=10)
    d.line((1370, 600, 1370, 700), fill=(40, 40, 40), width=10)
    person(d, 560, 900, 260, arms_up=True)
    person(d, 1080, 560, 170)
    d.text((470, 120), "INDOOR BADMINTON COURT", fill=(20, 60, 120), font=font(56))
    return img


def policy_page() -> Image.Image:
    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    d.text((100, 100), "EXAMPLE DIGITAL CAMPUS", fill="black", font=font(54))
    d.text((100, 190), "Active Workplace Policy 2026", fill="black", font=font(44))
    d.line((100, 270, 1140, 270), fill="black", width=3)
    body = [
        "1. Purpose",
        "This policy commits Example Digital Campus to a workplace where",
        "every employee can be physically active during the working day.",
        "",
        "2. Facilities",
        "The on-site Fitness Center, the indoor badminton court and the",
        "stairwells are open to all employees from 6:00 AM to 9:00 PM.",
        "Showers and changing rooms are provided on the ground floor.",
        "",
        "3. Activity breaks",
        "Teams take a five-minute activity break every working hour and",
        "are encouraged to hold walking meetings.",
        "",
        "4. Promotion",
        "Posters and signage at lifts and stairs promote taking the stairs.",
        "The Wellness Team runs an annual sports week for employees.",
        "",
        "Approved by the Managing Director, 1 April 2026",
    ]
    for i, line in enumerate(body):
        d.text((100, 320 + i * 58), line, fill="black", font=font(34) if line[:2].rstrip(".").isdigit() else regular(32))
    return img


def car_park() -> Image.Image:
    img = Image.new("RGB", (1600, 1000), (150, 170, 190))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 380, 1600, 1000), fill=(95, 95, 100))                    # tarmac
    for x in range(80, 1600, 260):
        d.line((x, 520, x - 60, 1000), fill="white", width=8)
    colours = [(180, 40, 40), (40, 70, 160), (230, 230, 230), (30, 30, 30), (200, 160, 30)]
    for i, x in enumerate(range(120, 1500, 260)):                             # cars
        c = colours[i % len(colours)]
        d.rounded_rectangle((x, 660, x + 200, 820), radius=30, fill=c)
        d.rounded_rectangle((x + 30, 600, x + 170, 680), radius=24, fill=c)
        d.rectangle((x + 45, 615, x + 155, 665), fill=(170, 200, 230))
        for wx in (x + 40, x + 160):
            d.ellipse((wx - 25, 800, wx + 25, 850), fill=(20, 20, 20))
    d.rectangle((560, 90, 1040, 250), fill=(20, 60, 160))
    d.text((620, 120), "P  PARKING", fill="white", font=font(80))
    d.text((640, 270), "BASEMENT LEVEL 2", fill=(30, 30, 30), font=font(40))
    return img


def fitness_banner() -> Image.Image:
    img = Image.new("RGB", (1600, 1100), (140, 190, 235))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 700, 1600, 1100), fill=(180, 60, 50))                    # running track
    for y in range(760, 1100, 70):
        d.line((0, y, 1600, y), fill="white", width=4)
    d.rectangle((140, 80, 1460, 560), fill="white", outline=(20, 90, 160), width=12)
    d.text((200, 120), "ANNUAL CORPORATE", fill=(20, 90, 160), font=font(78))
    d.text((200, 215), "FITNESS DRIVE 2026", fill=(20, 90, 160), font=font(78))
    d.text((200, 330), "20 - 22 NOV 2026", fill=(200, 60, 40), font=font(58))
    d.text((200, 410), "Example Stadium Athletics Complex, Hyderabad", fill=(40, 40, 40), font=regular(40))
    d.text((200, 470), "Organised by Example Health Alliance", fill=(40, 40, 40), font=regular(40))
    d.line((180, 560, 180, 720), fill=(80, 80, 80), width=14)                # banner poles
    d.line((1420, 560, 1420, 720), fill=(80, 80, 80), width=14)
    for i, x in enumerate(range(260, 1400, 170)):
        person(d, x, 960 + (i % 2) * 40, 230, colour=(20, 20, 60), arms_up=i % 3 == 0)
    return img


def track_aerobics() -> Image.Image:
    img = Image.new("RGB", (1600, 1000), (150, 200, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 300, 1600, 1000), fill=(70, 150, 80))                    # infield grass
    d.ellipse((-300, 380, 1900, 1400), outline=(180, 60, 50), width=120)     # track curve
    d.rectangle((380, 230, 1220, 470), fill=(240, 240, 240), outline=(20, 90, 160), width=6)
    d.text((410, 245), "ANNUAL CORPORATE FITNESS DRIVE 2026", fill=(20, 90, 160), font=font(38))
    d.text((410, 300), "DAY 1 - 20 NOV 2026 - 06:30 MORNING AEROBICS", fill=(200, 60, 40), font=font(30))
    d.text((410, 350), "Example Stadium Athletics Complex, Hyderabad", fill=(40, 40, 40), font=regular(30))
    d.text((410, 400), "Organised by Example Health Alliance", fill=(40, 40, 40), font=regular(30))
    person(d, 800, 650, 200, colour=(200, 40, 40), arms_up=True)              # the instructor
    for row, y in enumerate((760, 900)):
        for x in range(200, 1450, 180):
            person(d, x + (row * 90), y, 170 + row * 20, colour=(20, 20, 70), arms_up=True)
    d.text((40, 30), "EXAMPLE STADIUM", fill=(255, 255, 255), font=font(48))
    return img


def menu_board() -> Image.Image:
    img = Image.new("RGB", (1200, 1500), (60, 40, 30))
    d = ImageDraw.Draw(img)
    d.rectangle((80, 80, 1120, 1420), fill=(25, 25, 25), outline=(160, 120, 70), width=20)
    d.text((300, 140), "TODAY'S MENU", fill="white", font=font(80))
    items = [("Chicken Biryani", "320"), ("Paneer Butter Masala", "260"), ("Masala Dosa", "120"),
             ("Veg Fried Rice", "180"), ("Gulab Jamun", "90"), ("Cold Coffee", "110")]
    for i, (name, price) in enumerate(items):
        d.text((160, 330 + i * 150), name, fill=(250, 230, 160), font=regular(54))
        d.text((900, 330 + i * 150), f"Rs {price}", fill="white", font=regular(54))
    return img


# ---------------------------------------------------------------- files

def _dms(value: float) -> tuple[float, float, float]:
    value = abs(value)
    d = int(value)
    m = int((value - d) * 60)
    s = round((value - d - m / 60) * 3600, 2)
    return float(d), float(m), s


def save_photo(img: Image.Image, path: Path, at: tuple[float, float] | None = None, taken: str | None = None) -> None:
    """A JPEG as a phone camera writes it: the position and the time in its EXIF."""
    exif = Image.Exif()
    exif[0x010F] = "Samsung"
    exif[0x0110] = "Galaxy A35"
    if taken:
        exif.get_ifd(0x8769)[36867] = taken.replace("-", ":", 2)
    if at:
        gps = exif.get_ifd(0x8825)
        gps[1], gps[2] = ("N" if at[0] >= 0 else "S"), _dms(at[0])
        gps[3], gps[4] = ("E" if at[1] >= 0 else "W"), _dms(at[1])
    img.save(path, "JPEG", quality=88, exif=exif)


def near(base: tuple[float, float], north_m: float, east_m: float) -> tuple[float, float]:
    """A position `north_m` and `east_m` metres from `base`."""
    import math

    return (base[0] + north_m / 111_320, base[1] + east_m / (111_320 * math.cos(math.radians(base[0]))))


def write(folder: str, package: dict, files: dict[str, callable]) -> None:
    out = HERE / folder
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file():
            old.unlink()
    for name, make in files.items():
        make(out / name)
    (out / "package.json").write_text(json.dumps({"success": True, "message": "OK", "data": package},
                                                  indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{folder}: {', '.join(files)}")


def yes(qid: int, section: str, question: str) -> dict:
    return {"question_id": qid, "section": section, "question": question, "answer_type": "yes_no",
            "answer": "Yes", "raw": {"bool": 1, "number": None, "text": None, "option_id": None}}


def photo_item(eid: int, req: int, title: str, name: str, at: tuple[float, float]) -> dict:
    return {"id": eid, "requirement_id": req, "requirement_title": title, "kind": "photo", "name": name,
            "mime_type": "image/jpeg", "url": f"/uploads/{name}", "source": "camera",
            "latitude": at[0], "longitude": at[1], "captured_at": SUBMITTED, "requires_gps": True}


def certification(app_id: int, number: str, evidence: list[dict]) -> dict:
    return {
        "target_type": "certification", "application_id": app_id, "application_no": number,
        "application_type": "new",
        "institution": {
            "name": "Example Digital Campus", "category_id": 1,
            "category": "Workplace / Worksite / Office / Hospital",
            "address": "Plot 22, Phase 2, Example Tech Park", "country": "India", "region": "Telangana",
            "city": "Hyderabad", "pincode": "500081",
            "full_address": "Plot 22, Phase 2, Example Tech Park, Hyderabad, Telangana, India, 500081",
            "latitude": CAMPUS[0], "longitude": CAMPUS[1], "location_source": "pin",
            "details": [{"key": "total_employees", "label": "Total Employees", "value": "3500"},
                        {"key": "has_gym", "label": "On-site Gym / Fitness Room", "value": "Yes - Onsite Fitness Center"},
                        {"key": "floors_in_building", "label": "Number of Floors", "value": "6"}],
        },
        "questionnaire_answers": [
            yes(1, "Infrastructure / Amenities",
                "Are designated areas available for exercise, such as converted spaces or an on-site gym within the premises?"),
            yes(3, "Infrastructure / Amenities",
                "Is active infrastructure in place: walking trails or paths, well-lit accessible stairwells, bicycle parking?"),
            yes(7, "Organizational / Policy",
                "Are periodic physical activity information resources, sessions or messages provided (posters, signage, emails)?"),
            yes(8, "Organizational / Policy",
                "Is there access to online or offline PA / fitness classes (concessions for classes or memberships)?"),
        ],
        "evidence_files": evidence,
        "submitted_at": SUBMITTED,
        "ai_validation_context": {"callback_url": f"http://localhost:4000/api/certification/applications/{app_id}/ai-validation"},
    }


def program(prog_id: int, number: str, title: str, kind: str, description: str, organiser: str,
            venue: dict, start: str, end: str, schedule: list[tuple[str, str]], evidence: list[dict]) -> dict:
    return {
        "target_type": "program", "program_id": prog_id, "program_no": number,
        "program_name": title, "title": title, "program_type": kind, "description": description,
        "organization": {"entity_name": organiser, "organization_type": "Institution"},
        "venue": venue, "dates": {"start_date": start, "end_date": end},
        "schedule": [{"time": t, "title": s} for t, s in schedule],
        "evidence_materials": evidence, "submitted_at": SUBMITTED,
        "ai_validation_context": {"callback_url": f"http://localhost:4000/api/programs/{prog_id}/ai-validation"},
    }


def pdf(img: Image.Image, path: Path) -> None:
    img.save(path, "PDF", resolution=150)


def main() -> None:
    day_before = "2026-12-04 "
    # 1. Certification, to be accepted: each photo shows its requirement, taken on the campus the day before.
    write("certification_accept", certification(9101, "APP-CERT-SAMPLE-ACCEPT", [
        photo_item(61, 1, "Safe Exercise Area", "fitness_center.jpg", DECLARED),
        photo_item(62, 2, "PA Promotion Signage", "stairs_poster.jpg", DECLARED),
        photo_item(63, 3, "Sports / Fitness Facilities", "badminton_court.jpg", DECLARED),
        {"id": 64, "requirement_id": 4, "requirement_title": "PA Policy Document", "kind": "document",
         "name": "active_workplace_policy_2026.pdf", "mime_type": "application/pdf",
         "url": "/uploads/active_workplace_policy_2026.pdf", "source": "upload", "captured_at": SUBMITTED,
         "requires_gps": False},
    ]), {
        "61_fitness_center.jpg": lambda p: save_photo(gym(), p, near(DECLARED, 12, -8), day_before + "09:41:07"),
        "62_stairs_poster.jpg": lambda p: save_photo(stairs_poster(), p, near(DECLARED, -15, 10), day_before + "09:46:52"),
        "63_badminton_court.jpg": lambda p: save_photo(badminton_hall(), p, near(DECLARED, 20, 18), day_before + "09:55:20"),
        "64_active_workplace_policy_2026.pdf": lambda p: pdf(policy_page(), p),
    })

    # 2. Certification, to be rejected: the exercise-area photo is a car park, taken in Bengaluru.
    write("certification_reject", certification(9102, "APP-CERT-SAMPLE-REJECT", [
        photo_item(71, 1, "Safe Exercise Area", "exercise_area.jpg", DECLARED),
        photo_item(72, 2, "PA Promotion Signage", "stairs_poster.jpg", DECLARED),
    ]), {
        "71_exercise_area.jpg": lambda p: save_photo(car_park(), p, ELSEWHERE, "2026-12-03 18:12:44"),
        "72_stairs_poster.jpg": lambda p: save_photo(stairs_poster(), p, near(DECLARED, -15, 10), day_before + "09:46:52"),
    })

    venue = {"venue_name": "Example Stadium Athletics Complex", "city": "Hyderabad", "region": "Telangana",
             "country": "India", "pincode": "500032",
             "full_address": "Example Stadium Athletics Complex, Old Highway Road, Hyderabad, Telangana, India, 500032"}
    schedule = [("06:30 AM", "Morning Aerobics & Group Stretching on Grounds"), ("08:00 AM", "5K Walkathon & Cycling Sprint"),
                ("11:00 AM", "Desk Ergonomics & Active Posture Masterclass"),
                ("04:00 PM", "Inter-Corporate Badminton & Table Tennis Tournament")]
    # 3. Program, to be accepted: the banner names the program, its dates, venue and organiser.
    write("program_accept", program(
        9201, "PRG-SAMPLE-ACCEPT", "Annual Corporate Fitness Drive 2026", "Activity Drive",
        "A 3-day workplace wellness initiative with track fitness drills, active posture clinics, and sports "
        "challenges to encourage daily physical activity.", "Example Health Alliance", venue,
        "2026-11-20", "2026-11-22", schedule,
        [{"id": 1, "name": "event_banner.jpg", "mime_type": "image/jpeg", "url": "/uploads/evidence/event_banner.jpg"},
         {"id": 2, "name": "morning_aerobics.jpg", "mime_type": "image/jpeg", "url": "/uploads/evidence/morning_aerobics.jpg"}],
    ), {
        "1_event_banner.jpg": lambda p: save_photo(fitness_banner(), p, None, "2026-11-20 06:52:10"),
        "2_morning_aerobics.jpg": lambda p: save_photo(track_aerobics(), p, None, "2026-11-20 07:05:33"),
    })

    # 4. Program, to be rejected: the same kind of program, but the photos show nothing of it.
    write("program_reject", program(
        9202, "PRG-SAMPLE-REJECT", "Inter-School Yoga Week 2026", "Activity Drive",
        "A week of morning yoga sessions for students of five partner schools, led by certified instructors "
        "on the school grounds.", "Example Schools Council",
        {"venue_name": "Example Public School Grounds", "city": "Hyderabad", "region": "Telangana",
         "country": "India", "pincode": "500034",
         "full_address": "Example Public School Grounds, Banjara Hills, Hyderabad, Telangana, India, 500034"},
        "2026-11-24", "2026-11-28", [("06:30 AM", "Sun Salutation for Beginners"), ("07:30 AM", "Breathing and Balance")],
        [{"id": 1, "name": "yoga_session.jpg", "mime_type": "image/jpeg", "url": "/uploads/evidence/yoga_session.jpg"},
         {"id": 2, "name": "school_grounds.jpg", "mime_type": "image/jpeg", "url": "/uploads/evidence/school_grounds.jpg"}],
    ), {
        "1_yoga_session.jpg": lambda p: save_photo(car_park(), p, None, "2026-11-25 19:20:00"),
        "2_school_grounds.jpg": lambda p: save_photo(menu_board(), p, None, "2026-11-25 13:02:41"),
    })


if __name__ == "__main__":
    main()
