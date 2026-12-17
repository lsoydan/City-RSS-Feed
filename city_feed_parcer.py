import os
import json
import re
import time
import feedparser
from pydantic import BaseModel, Field
from typing import Literal, Optional
from google import genai
from google.genai import types

# 1. Configuration
FEED_MAP = {
    "City of Chattanooga": "PdN33cuT336K8vmC",
    "Events": "UCma6BIDGdYc5ElW",
    "City Job Postings": "qKe272dsP2brLIb5",
    "Mayor's Updates": "LTs3Zw710ixkkYP7",
    "311": "NQ181GaRdZgtNKvu",
    "Arts, Culture, & Creative Economy": "lGTNdiDM9ecyOkNw",
    "City Council": "Dg85HPBbJpF9xdPh",
    "Community Development": "eIqe3O4Mlm44tyoP",
    "Early Learning": "mXQ7ghtQUvXGP9FW",
    "Family Justice Center": "GNEGjqByj59C1blF",
    "Fire": "SrwJ0VaTUmXjeUjT",
    "Library": "US5lBhTDrOIrDydn",
    "Mayor's Council for Women": "1YjbzL9irBfdGl7C",
    "Mayor's Council on Disability": "yBRlakwD2dcDSAd1",
    "Mayor's Council on Livability and Aging": "145MgxnRLU94ZbCa",
    "Mayor's Youth Council": "82uM5mcbpkIo93Od",
    "National Park City": "He5YPMK6X7e3y8iM",
    "Office of Community Health": "eSt1Pg9lB8gSmXYJ",
    "Office of Family Empowerment": "vgd2eIj4ItLXG65T",
    "Outdoor Chattanooga": "XVe7oDNfYyUXZOSu",
    "Parks & Outdoors": "8hFrcyckecmlRG7k",
    "Police": "fcbU6eKnKMNpgYtd",
    "Public Works": "zHd32de2UhbxklCC",
    "Regional Planning Agency": "cFN86DkPgWksrrOs",
    "Wastewater": "DvnvLL2j92fAm7dz"
}

CODE_TO_CATEGORY = {
    "GOV": "Local Government in Action",
    "EVENT": "Events & Connecting",
    "SAFE": "Community Safety",
    "JOBS": "Advance Your Career",
    "HELP": "Help When You Need It",
    "FAM": "For Families, Kids & Teens",
    "BUS": "Grow a Business",
    "CEL": "Applause & Accolades",
    "VOL": "Volunteer & Give Back",
}

DATA_FILE = "processed_city_feed.json"
PROCESSED_LOG = "processed_city_guids.txt"

# Initialize Gemini client (reads GEMINI_API_KEY from environment)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Multi-label binary schema matching the classification instructions
class PostClassification(BaseModel):
    GOV: Literal[0, 1] = Field(description="1 if Local Government in Action, else 0.")
    EVENT: Literal[0, 1] = Field(description="1 if Events & Connecting, else 0.")
    SAFE: Literal[0, 1] = Field(description="1 if Community Safety, else 0.")
    JOBS: Literal[0, 1] = Field(description="1 if Advance Your Career, else 0.")
    HELP: Literal[0, 1] = Field(description="1 if Help When You Need It, else 0.")
    FAM: Literal[0, 1] = Field(description="1 if Families, Kids & Teens, else 0.")
    BUS: Literal[0, 1] = Field(description="1 if Grow a Business, else 0.")
    CEL: Literal[0, 1] = Field(description="1 if Applause & Accolades, else 0.")
    VOL: Literal[0, 1] = Field(description="1 if Volunteer, else 0.")
    is_event: bool = Field(
        default=False,
        description="True ONLY if advertising a future public gathering, meeting, festival, class, or cleanup."
    )
    location: Optional[str] = Field(
        default=None, description="Venue or address if an Event or Job, otherwise null."
    )
    event_date: Optional[str] = Field(
        default=None, description="Formatted date (e.g., 'Jan 15, 2027') if an Event, otherwise null."
    )
    event_time: Optional[str] = Field(
        default=None, description="Time window (e.g., '10:00 AM - 2:00 PM') if an Event, otherwise null."
    )
    hours: Optional[str] = Field(
        default=None, description="Schedule (e.g., 'Full-Time', 'Part-Time') if a Job, otherwise null."
    )
    salary: Optional[str] = Field(
        default=None, description="Pay rate or salary range if a Job, otherwise null."
    )

def load_processed_guids():
    if os.path.exists(PROCESSED_LOG):
        with open(PROCESSED_LOG, "r") as f:
            return set(line.strip() for line in f)
    return set()

def save_processed_guid(guid):
    with open(PROCESSED_LOG, "a") as f:
        f.write(f"{guid}\n")

def load_existing_feed():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def clean_html_tags(text):
    clean = re.compile('<.*?>')
    return re.sub(clean, '', text).strip()

def classify_post_with_gemini(description, dept_name):
    prompt = f"""
Social Media Post Classification Instructions
Objective: Classify the social media post below from '{dept_name}' into one or more of nine categories based on its content, intended audience, and primary communicative purpose.
Evaluate all nine categories and assign:
- 1: The post meets the category's classification criteria.
- 0: The post does not meet the category's classification criteria.
A post may receive multiple classifications, but only when each category is independently supported by substantive content.

Categories:
1. GOV (Local Government in Action): Official government meetings, agendas, votes, planning, policies, budgets, grants, public works/maintenance, operations, election info. Do NOT assign GOV solely because a government agency published the post.
2. EVENT (Events & Connecting): Social gatherings, festivals, concerts, fairs, markets, meetups, recreational classes, grand openings, open houses, community celebrations. Do NOT assign EVENT just because a date/location is mentioned.
3. SAFE (Community Safety): Fires, shootings, collisions, police investigations, emergency responses, road closures/detours, utility/environmental hazards, emergency alerts, preventive safety education. Do NOT assign SAFE just for mentioning police/fire (recognition -> CEL).
4. JOBS (Advance Your Career): Job openings, recruitment, job fairs, workforce training, credentials (CDL/CNA), apprenticeships, internships, resume/career coaching, job placement outcomes.
5. HELP (Help When You Need It): Financial assistance, utility relief, SNAP/Medicaid/Medicare, food pantries, childcare subsidies, affordable healthcare, rental/housing/weatherization help, re-entry/legal aid, emergency relief.
6. FAM (Families, Kids & Teens): Youth sports/camps/arts/STEM/tutoring, after-school/summer learning, teen leadership, parenting workshops, childcare enrollment/early learning, youth safety education. Do NOT assign FAM just because an event is "family-friendly".
7. BUS (Grow a Business): Small business workshops, entrepreneurship classes, business grants/loans/capital, licensing/permitting/legal guidance, bookkeeping/marketing, entrepreneur mentorship, AI/tech training for business. Business spotlights -> CEL.
8. CEL (Applause & Accolades): Awards, honors, graduations, retirements, milestones, employee/police/fire/teacher/volunteer recognition, business spotlights, holiday greetings, seasonal well wishes.
9. VOL (Volunteer): Recruiting unpaid helpers for cleanups, litter removal, tree planting, community service days, volunteer orientations, unpaid mentoring/event staffing.

Tie-Breaking Rules:
- Government vs. Safety: Active incidents/hazards -> SAFE; routine maintenance/planning -> GOV.
- Events vs. Families: Specifically for kids/teens/parents -> FAM; general events welcoming families -> EVENT.
- Events vs. Jobs: Job fairs/career workshops -> JOBS.
- Events vs. Business: Business workshops/classes -> BUS.
- Events vs. Volunteer: Unpaid labor/service -> VOL; social enjoyment -> EVENT.
- Events vs. Recognition: Invitations to upcoming ceremonies -> EVENT; celebrating/thanking -> CEL.
- Safety vs. Recognition: Recognizing police/fire -> CEL; incident reports -> SAFE.
- Safety vs. Families: Active incidents involving kids/schools -> SAFE; youth safety education -> FAM.
- Jobs vs. Business: Employment -> JOBS; entrepreneurship -> BUS.
- Jobs vs. Help: Workforce training only -> JOBS; need-based assistance + training -> HELP=1 and JOBS=1.
- Families vs. Help: Childcare enrollment/early ed -> FAM; childcare subsidies/financial aid -> HELP.
- Business vs. Recognition: Business development -> BUS; business spotlights -> CEL.
- Volunteer vs. Recognition: Recruiting volunteers -> VOL; thanking volunteers -> CEL.
- Safety vs. Help: Emergency warnings -> SAFE; relief/assistance -> HELP.

Also extract event or job metadata (is_event, location, event_date, event_time, hours, salary) if explicitly mentioned.

Post Text:
{description}
"""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-4-hydrogen",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PostClassification,
                    temperature=0.0,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                wait = 5 * (attempt + 1)
                print(f"Model busy (503). Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"Gemini classification error: {e}")
                break

    return {
        "GOV": 0, "EVENT": 0, "SAFE": 0, "JOBS": 0, "HELP": 0,
        "FAM": 0, "BUS": 0, "CEL": 0, "VOL": 0,
        "is_event": False, "location": None, "event_date": None,
        "event_time": None, "hours": None, "salary": None,
    }

def main():
    print("Running City Feed pipeline with Gemini 4 (Multi-Label 0/1 Schema)...")
    processed_guids = load_processed_guids()
    existing_feed = load_existing_feed()
    new_entries_found = False

    for dept_name, feed_id in FEED_MAP.items():
        print(f"Processing feed: {dept_name}...")
        rss_url = f"https://rss.app/feeds/{feed_id}.xml"
        feed = feedparser.parse(rss_url)

        for entry in reversed(feed.entries):
            guid = entry.get("id") or entry.get("link")
            if guid in processed_guids:
                continue

            summary_content = entry.get("summary", "") or entry.get("description", "")
            clean_description = clean_html_tags(summary_content)
            clean_description = re.sub(r'^\[.*?\]', '', clean_description).strip()

            if not clean_description or len(clean_description) < 20:
                save_processed_guid(guid)
                processed_guids.add(guid)
                continue

            image_url = None
            img_match = re.search(r'<img[^>]+src="([^">]+)"', summary_content)
            if img_match:
                image_url = img_match.group(1)

            ai_result = classify_post_with_gemini(clean_description, dept_name)

            labels = {code: int(ai_result.get(code, 0)) for code in CODE_TO_CATEGORY}
            matched_categories = [
                name for code, name in CODE_TO_CATEGORY.items() if labels[code] == 1
            ]
            primary_category = matched_categories[0] if matched_categories else "Uncategorized"

            authors_data = entry.get("authors", [])
            if not authors_data and entry.get("author"):
                authors_data = [{"name": entry.get("author")}]

            new_post = {
                "url": entry.get("link", ""),
                "image": image_url,
                "content_text": clean_description,
                "department": dept_name,
                "category": primary_category,
                "categories": matched_categories,
                "labels": labels,
                "is_event": ai_result.get("is_event", False),
                "location": ai_result.get("location"),
                "event_date": ai_result.get("event_date"),
                "event_time": ai_result.get("event_time"),
                "hours": ai_result.get("hours"),
                "salary": ai_result.get("salary"),
                "date_published": entry.get("published", entry.get("updated", "")),
                "authors": authors_data,
            }

            existing_feed.insert(0, new_post)
            new_entries_found = True

            save_processed_guid(guid)
            processed_guids.add(guid)

    if new_entries_found:
        existing_feed = existing_feed[:300]
        with open(DATA_FILE, "w") as f:
            json.dump(existing_feed, f, indent=2)

    print("City Feed pipeline complete.")

if __name__ == "__main__":
    main()