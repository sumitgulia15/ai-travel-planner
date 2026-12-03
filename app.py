import os
import re
import time
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from city_data import CITY_DATA

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI Smart Travel Planner",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# Custom CSS — Theme, Cards, Animations
# ==========================================

st.markdown("""
<style>
@import urlhttps://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Hide default streamlit chrome bits */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Lock main content area to a consistent light background,
   independent of the viewer's system/Streamlit dark-mode setting */
[data-testid="stAppViewContainer"] {
    background: #f8fafc;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stAppViewContainer"] .block-container,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5,
[data-testid="stAppViewContainer"] h6,
[data-testid="stAppViewContainer"] strong,
[data-testid="stAppViewContainer"] td,
[data-testid="stAppViewContainer"] th {
    color: #1e293b;
}

/* Native bordered containers (used for the itinerary tab panels) —
   restyle to match the glow-card look instead of Streamlit's plain default border */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
}
[data-testid="stVerticalBlockBorderWrapper"] h1,
[data-testid="stVerticalBlockBorderWrapper"] h2,
[data-testid="stVerticalBlockBorderWrapper"] h3 {
    color: #4338ca;
}

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    padding: 2.8rem 2rem;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 1.8rem;
    box-shadow: 0 10px 30px rgba(102, 126, 234, 0.35);
    animation: fadeIn 0.8s ease-in-out;
}
.hero h1 {
    color: white;
    font-size: 2.6rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
    text-shadow: 0 2px 10px rgba(0,0,0,0.2);
}
.hero p {
    color: rgba(255,255,255,0.92);
    font-size: 1.05rem;
    font-weight: 400;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(-12px);}
    to {opacity: 1; transform: translateY(0);}
}

/* Glass-style info cards */
.glow-card {
    background: white;
    border-radius: 16px;
    padding: 1.4rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    border: 1px solid rgba(102, 126, 234, 0.12);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 1rem;
}
.glow-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 28px rgba(102, 126, 234, 0.18);
}
.glow-card, .glow-card * {
    color: #1e293b !important;
}
.glow-card h4 {
    color: #4338ca !important;
    margin: 0 0 0.5rem 0;
    font-size: 1.05rem;
}
.glow-card b {
    color: #4338ca !important;
}
.glow-card p {
    margin: 0.3rem 0 0 0;
    line-height: 1.6;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
}
[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(255,255,255,0.08);
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.15);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    font-weight: 600;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1rem;
    transition: all 0.25s ease;
    box-shadow: 0 4px 14px rgba(102, 126, 234, 0.35);
}
.stButton>button:hover {
    transform: scale(1.02);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.5);
}

/* Metric cards row */
.metric-box {
    background: linear-gradient(135deg, #f5f7ff, #eef1ff);
    border-radius: 14px;
    padding: 1rem;
    text-align: center;
    border: 1px solid rgba(102, 126, 234, 0.15);
}
.metric-box .label {
    font-size: 0.8rem;
    color: #6b7280;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.metric-box .value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #4338ca;
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
}
.stTabs [data-baseweb="tab"] {
    background-color: #f3f4f6;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
}

/* Section divider text */
.section-label {
    font-weight: 700;
    font-size: 1.1rem;
    color: #4338ca;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("❌ Gemini API Key not found.")
    st.info("Please add GEMINI_API_KEY in your .env file.")
    st.stop()

# ==========================================
# Gemini Client
# ==========================================

client = genai.Client(api_key=api_key)

# Models to try, in order. The first is preferred; if it's overloaded
# (503/"high demand") we fall back to the next one rather than failing
# the whole request outright.
# NOTE: keep this list current — Google periodically retires model aliases
# for new accounts (e.g. gemini-2.5-flash was retired in favor of
# gemini-3.6-flash). If you start seeing 404 NOT_FOUND errors here, check
# https://ai.google.dev/gemini-api/docs/models for the current model names.
GEMINI_MODEL_FALLBACK_CHAIN = ("gemini-flash-latest", "gemini-3.6-flash")

# ==========================================
# Smart Cache
# ==========================================

travel_cache = {}

# ==========================================
# Gemini call with retry + model fallback
# ==========================================

def generate_with_fallback(prompt, models=GEMINI_MODEL_FALLBACK_CHAIN, max_attempts=4, base_delay=1):
    """
    Call Gemini's generate_content, retrying with exponential backoff on
    transient server errors (503 UNAVAILABLE / high demand), and moving on
    to the next model in `models` if a given model keeps failing or turns
    out not to exist (404, e.g. a retired/renamed model alias).

    Returns (response, model_name_used).
    Raises the last error if every model in the chain is exhausted.
    Raises immediately (no retry) on other client errors, e.g. bad request
    or auth failures, since retrying those just wastes time.
    """
    last_error = None

    for model_name in models:
        for attempt in range(max_attempts):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response, model_name
            except errors.ServerError as e:
                # Transient (e.g. 503 high demand) — worth retrying this model
                last_error = e
                if attempt < max_attempts - 1:
                    wait = min(base_delay * (2 ** attempt), 20)
                    time.sleep(wait)
            except errors.ClientError as e:
                # e.g. 404 model not found/retired, 400 bad request. Retrying
                # the same model won't help — remember the error and move on
                # to the next model in the chain immediately.
                last_error = e
                break
            # Any other exception type propagates immediately, since it's
            # not something this function knows how to recover from.

    # Every model in the chain failed
    raise last_error


# ==========================================
# PDF Generator
# ==========================================

def create_pdf(text):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    story = []
    for line in text.split("\n"):
        if line.strip():
            story.append(Paragraph(line, styles["BodyText"]))
    doc.build(story)
    buffer.seek(0)
    return buffer


@st.cache_resource
def build_similarity_index():
    """
    Build a scikit-learn TF-IDF similarity index over CITY_DATA.
    Each city's 'places', 'foods' and 'packing' lists are combined into a
    text profile; cosine similarity between profiles gives a simple
    content-based measure of how alike two destinations are.
    """
    city_names = list(CITY_DATA.keys())
    profiles = []
    for name in city_names:
        info = CITY_DATA[name]
        text_parts = (
            info.get("places", [])
            + info.get("foods", [])
            + info.get("packing", [])
        )
        profiles.append(" ".join(text_parts))

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(profiles)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return city_names, similarity_matrix


def get_similar_destinations(destination, top_n=3):
    """Return up to top_n (city, similarity_score) pairs most similar to `destination`."""
    if len(CITY_DATA) < 2:
        return []

    city_names, similarity_matrix = build_similarity_index()

    dest_title = destination.title()
    if dest_title not in city_names:
        return []

    idx = city_names.index(dest_title)
    scores = list(enumerate(similarity_matrix[idx]))
    scores.sort(key=lambda x: x[1], reverse=True)

    similar = []
    for i, score in scores:
        if city_names[i] == dest_title or score <= 0:
            continue
        similar.append((city_names[i], score))
        if len(similar) >= top_n:
            break

    return similar


def split_into_sections(text):
    """Split the AI response into (heading, content) sections based on '# ' headers."""
    pattern = r"(?m)^#\s+(.+)$"
    matches = list(re.finditer(pattern, text))
    if not matches:
        return [("📄 Full Plan", text)]

    sections = []
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        sections.append((heading, content))
    return sections


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:
    st.markdown("## 🌍 Travel Planner")
    st.caption("Plan smarter, travel better ✈️")
    st.markdown("---")

    st.markdown("#### 📍 Trip Details")

    source = st.text_input("Starting Location", placeholder="e.g. Delhi")
    destination = st.text_input("Destination", placeholder="e.g. Goa")

    col_a, col_b = st.columns(2)
    with col_a:
        budget = st.selectbox("💰 Budget", ["Low", "Medium", "High"])
    with col_b:
        trip_type = st.selectbox("🎯 Type", ["Solo", "Family", "Friends", "Couple", "Business"])

    days = st.slider("📅 Duration (Days)", min_value=1, max_value=15, value=3)

    st.markdown("---")

    generate = st.button("🚀 Generate Travel Plan", use_container_width=True)

    st.markdown("---")
    st.markdown("#### ✨ Features")
    feature_list = [
        "AI Powered Itinerary",
        "Budget Planning",
        "Hotel Suggestions",
        "Local Food Guide",
        "Packing Checklist",
        "PDF Download",
    ]
    for f in feature_list:
        st.markdown(f"✅ {f}")

# ==========================================
# Hero Header
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🌍 AI Smart Travel Planner</h1>
    <p>Turn your next trip idea into a complete, personalized itinerary — powered by Gemini AI</p>
</div>
""", unsafe_allow_html=True)

st.info("💡 Tip: Enter complete city names for better recommendations.")

# ==========================================
# Generate Travel Plan
# ==========================================

if generate:

    if source.strip() == "" or destination.strip() == "":
        st.warning("Please enter both Source and Destination.")
        st.stop()

    cache_key = (source.lower(), destination.lower(), budget, days, trip_type)

    if cache_key in travel_cache:
        st.success("✅ Loaded from Cache")
        result = travel_cache[cache_key]

    else:
        city_info = CITY_DATA.get(destination.title())
        local_information = ""

        if city_info:
            st.markdown('<p class="section-label">📍 Local Travel Information</p>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="glow-card">
                    <b>🗓 Best Time to Visit</b><br>{city_info['best_time']}
                </div>
                <div class="glow-card">
                    <b>🍜 Famous Foods</b><br>• """ + "<br>• ".join(city_info["foods"]) + """
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="glow-card">
                    <b>📍 Must Visit Places</b><br>• """ + "<br>• ".join(city_info["places"]) + f"""
                </div>
                <div class="glow-card">
                    <b>🎒 Packing Essentials</b><br>• """ + "<br>• ".join(city_info["packing"]) + """
                </div>
                """, unsafe_allow_html=True)

            similar_destinations = get_similar_destinations(destination, top_n=3)
            if similar_destinations:
                st.markdown('<p class="section-label">🧭 You Might Also Like</p>', unsafe_allow_html=True)
                rec_cols = st.columns(len(similar_destinations))
                for rec_col, (city_name, score) in zip(rec_cols, similar_destinations):
                    with rec_col:
                        st.markdown(f"""
                        <div class="glow-card" style="text-align:center;">
                            <h4>{city_name}</h4>
                            <p>{int(round(score * 100))}% similar based on food, places &amp; packing style</p>
                        </div>
                        """, unsafe_allow_html=True)

            st.divider()

            local_information = f"""
Best Time to Visit:
{city_info['best_time']}

Famous Tourist Attractions:
{', '.join(city_info['places'])}

Famous Local Foods:
{', '.join(city_info['foods'])}

Packing Suggestions:
{', '.join(city_info['packing'])}
"""

        prompt = f"""
You are an expert travel planner.

Create a professional travel itinerary.

Source:
{source}

Destination:
{destination}

Budget:
{budget}

Duration:
{days} days

Trip Type:
{trip_type}

Local Context:
{local_information}

Include:
# 🌍 Trip Overview
# 📅 Day-wise Itinerary
# 💰 Budget Breakdown
# 🏨 Hotels
# 🍜 Local Foods
# 📍 Tourist Attractions
# 🎒 Packing Checklist
# 🛡 Safety Tips
# 🌤 Best Time To Visit

Make the response detailed, practical and well formatted.
"""

        with st.spinner("✨ Crafting your personalized itinerary..."):
            try:
                response, used_model = generate_with_fallback(prompt)
                result = response.text
                travel_cache[cache_key] = result
                if used_model != GEMINI_MODEL_FALLBACK_CHAIN[0]:
                    st.info(f"ℹ️ Primary model was overloaded — used fallback model **{used_model}** instead.")
            except errors.ServerError:
                st.error(
                    "⚠️ Gemini is currently experiencing very high demand across all available models. "
                    "This is on Google's side, not this app — please try again in a minute."
                )
                st.stop()
            except errors.ClientError as e:
                st.error(
                    "❌ Gemini rejected the request for every configured model "
                    f"({', '.join(GEMINI_MODEL_FALLBACK_CHAIN)}). This usually means a model name "
                    "is outdated/retired — check the error below for the model Google recommends instead, "
                    "and update GEMINI_MODEL_FALLBACK_CHAIN accordingly."
                )
                st.exception(e)
                st.stop()
            except Exception as e:
                st.error("❌ Failed to generate travel plan.")
                st.exception(e)
                st.stop()

    # ==========================================
    # Display Result
    # ==========================================

    st.success("✅ Travel Plan Generated Successfully!")

    # Trip summary metric cards
    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in zip(
        [m1, m2, m3, m4],
        ["Route", "Duration", "Budget", "Trip Type"],
        [f"{source} → {destination}", f"{days} days", budget, trip_type],
    ):
        with col:
            st.markdown(f"""
            <div class="metric-box">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabbed itinerary sections
    sections = split_into_sections(result)
    tab_labels = [heading for heading, _ in sections]
    tabs = st.tabs(tab_labels)

    for tab, (heading, content) in zip(tabs, sections):
        with tab:
            with st.container(border=True):
                st.markdown(content)

    st.markdown("<br>", unsafe_allow_html=True)

    pdf = create_pdf(result)

    st.download_button(
        label="📄 Download Travel Plan as PDF",
        data=pdf,
        file_name="AI_Travel_Plan.pdf",
        mime="application/pdf",
        use_container_width=True
    )

# ==========================================
# Travel Tips Section
# ==========================================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="glow-card">
        <h4>💡 Travel Tip</h4>
        <p>Keep digital copies of important documents such as your ID, passport, tickets, and hotel bookings.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="glow-card">
        <h4>🌤 Weather</h4>
        <p>Always check the destination's weather forecast before packing.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="glow-card">
        <h4>💳 Budget</h4>
        <p>Keep some emergency cash and use digital payments whenever possible.</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# About the Application
# ==========================================

st.divider()

with st.expander("ℹ About This Application"):
    st.write("""
AI Smart Travel Planner is an AI-powered application that generates personalized
travel itineraries based on your destination, budget, travel duration, and trip type.

### Features

- 🌍 Personalized AI Travel Plans
- 📅 Day-wise Itinerary
- 💰 Budget Estimation
- 🏨 Hotel Recommendations
- 🍜 Local Food Suggestions
- 📍 Tourist Attractions
- 🎒 Packing Checklist
- 🛡 Safety Tips
- 📄 PDF Download
- ⚡ Smart Cache
""")

# ==========================================
# Footer
# ==========================================

st.divider()

st.markdown(
    """
<center>

### 🌍 AI Smart Travel Planner

Developed by **Shubham Sharma, Asim Khan, Sumit Gulia**

Made with ❤️ using **Python, Streamlit and Google Gemini AI**

</center>
""",
    unsafe_allow_html=True
)
