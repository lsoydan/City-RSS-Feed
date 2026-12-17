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

# Initialize Gemini client (reads GEMINI_API_KEY from environment)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# 9 Card-Sorting Categories
CategoryType = Literal[
    "Local Government in Action",
    "Events & Connecting",
    "Community Safety",
    "Advance Your Career",
    "Help When You Need It",
    "For Families, Kids & Teens",
    "Grow a Business",
    "Applause & Accolades",
    "Volunteer & Give Back",
]

class PostClassification(BaseModel):
    category: CategoryType = Field(
        description="Exactly one of the 9 card-sorting categories."
    )
    is_event: bool = Field(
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
    You are an editorial classifier for the City of Chattanooga resident portal.
    Analyze the social media post below from '{dept_name}' and classify it into EXACTLY ONE of the 9 categories below based on our resident card-sorting rules:

    1. "Local Government in Action"
       - Choose when: Council meetings, livestreams, policy/planning updates (e.g., Transportation Plan), funding announcements, general city announcements, and non-emergency city/service alerts.
       - NOT here: Active emergencies (Community Safety), social events (Events & Connecting), or celebratory recognition (Applause & Accolades).
       - Default tie-break: When a government post doesn't cleanly fit elsewhere, default to this category.

    2. "Events & Connecting"
       - Choose when: The main purpose is getting people to show up, attend, and connect at a community/social event (e.g., festivals, Senior BINGO, Mahjong).
       - CAUTION: Do NOT use as a catch-all dumping ground.
       - NOT here: Events aimed explicitly at kids/teens (For Families, Kids & Teens), job fairs (Advance Your Career), business classes (Grow a Business), or cleanups (Volunteer & Give Back).

    3. "Community Safety"
       - Choose when: Active incidents, police/fire responses, hazards, emergency alerts, road/safety closures, and safety tips affecting movement or safety right now.
       - NOT here: Posts recognizing/congratulating firefighters or police (Applause & Accolades), or youth safety education programs (For Families, Kids & Teens).
       - Tie-break: If a post is both an incident and an official city update, favor Community Safety when the incident leads the headline.

    4. "Advance Your Career"
       - Choose when: Job openings ("Join our team"), hiring fairs, workforce/free job-training programs, or career opportunities.
       - NOT here: General kids/family classes (For Families, Kids & Teens) or programs framed around starting/growing a business (Grow a Business).

    5. "Help When You Need It"
       - Choose when: Assistance programs, benefits enrollment, food, health/Medicare info, housing/homeowner help, utility/energy assistance (e.g., LIHEAP), or re-entry resources.
       - Tie-break: Choose this when a post has an eligibility or "apply now" angle for a need-based program.

    6. "For Families, Kids & Teens"
       - Choose when: The intended audience is explicitly children, teens, or families (e.g., school-age programming, arts/sports registration, teen programs, parenting education).
       - Tie-break: Kids-focused content wins over Events & Connecting when both apply. For youth safety content, incidents/hazards go to Community Safety while programs/education go here.

    7. "Grow a Business"
       - Choose when: Aimed at small business owners or founders—workshops, peer learning circles, funding/capital, or legal Q&A for businesses.
       - Tie-break: A business-focused class goes here rather than Events & Connecting. Business spotlights/congratulations go to Applause & Accolades.

    8. "Applause & Accolades"
       - Choose when: The main purpose is to celebrate, thank, congratulate, or honor people, organizations, graduations, awards, recognition days, or business spotlights.
       - Tie-break: Recognition of police/firefighters goes here (NOT Community Safety).

    9. "Volunteer & Give Back"
       - Choose when: Asking the public to volunteer, participate in cleanups/tree plantings, or give back to the community.
       - NOT here: Paid job openings (Advance Your Career) or general social events (Events & Connecting).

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
        "category": "Local Government in Action",
        "is_event": False,
        "location": None,
        "event_date": None,
        "event_time": None,
        "hours": None,
        "salary": None,
    }

def main():
    print("Running City Feed pipeline with Gemini 4 (9 Card-Sorting Categories)...")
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

            authors_data = entry.get("authors", [])
            if not authors_data and entry.get("author"):
                authors_data = [{"name": entry.get("author")}]

            new_post = {
                "url": entry.get("link", ""),
                "image": image_url,
                "content_text": clean_description,
                "department": dept_name,
                "category": ai_result.get("category", "Local Government in Action"),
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