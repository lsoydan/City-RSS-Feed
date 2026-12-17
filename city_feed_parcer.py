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

DATA_FILE = "processed_city_feed.json"
PROCESSED_LOG = "processed_city_guids.txt"

# Initialize Gemini client (automatically reads GEMINI_API_KEY from environment)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Define structured schema aligned with your card-sorting categories & UI cards
class PostClassification(BaseModel):
    category: Literal["Events", "News", "Resources", "Jobs"] = Field(
        description="Primary category based on card sorting rules."
    )
    is_event: bool = Field(
        description="True ONLY if advertising a future public gathering, meeting, festival, or class."
    )
    location: Optional[str] = Field(
        default=None, description="Venue or address if an Event or Job, otherwise null."
    )
    event_date: Optional[str] = Field(
        default=None, description="Formatted date (e.g., 'Dec 14, 2026') if an Event, otherwise null."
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
    You are an editorial classifier for the City of Chattanooga resident portal.
    Analyze the social media post below from '{dept_name}' and classify it into exactly one category based on our card-sorting rules:

    - "Events": Upcoming public gatherings, festivals, workshops, classes, council/community meetings, or volunteer days with a future date/time. (Recaps of past events belong in "News".)
    - "Jobs": Job openings, hiring announcements, career fairs, or internship postings.
    - "Resources": Ongoing resident services, grants, utility/housing/health assistance, 311 service alerts, road closures, or public programs/guides.
    - "News": General city announcements, press releases, project milestones, awards, and past event recaps.

    Also extract event or job metadata (location, event_date, event_time, hours, salary) if explicitly mentioned in the post.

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
                    temperature=0.1,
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
        "category": "News",
        "is_event": False,
        "location": None,
        "event_date": None,
        "event_time": None,
        "hours": None,
        "salary": None,
    }

def main():
    print("Running City Feed pipeline with Gemini 4...")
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
            if img