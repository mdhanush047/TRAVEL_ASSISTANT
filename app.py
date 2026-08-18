import streamlit as st
import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Travel Explorer",
    page_icon="🌍",
    layout="wide"
)


# =========================================================
# LOAD TRAVEL DATA
# =========================================================

@st.cache_data
def load_travel_data():

    with open("travel_data.json", "r", encoding="utf-8") as file:
        return json.load(file)


travel_data = load_travel_data()


# =========================================================
# LOAD AI MODEL
# =========================================================

@st.cache_resource
def load_model():

    base_model = "Qwen/Qwen2.5-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    model = AutoModelForCausalLM.from_pretrained(
        base_model
    )

    model = PeftModel.from_pretrained(
        model,
        "./output"
    )

    return tokenizer, model


# =========================================================
# FIND RELEVANT PLACES
# =========================================================

def find_relevant_places(question, data):

    question_lower = question.lower()

    words = re.findall(
        r"[a-zA-Z]+",
        question_lower
    )

    stop_words = {
        "the", "a", "an", "is", "are",
        "in", "on", "at", "to", "for",
        "of", "and", "or", "with",
        "me", "my", "i", "want",
        "suggest", "recommend", "some",
        "places", "place", "visit",
        "travel", "trip", "near"
    }

    keywords = [
        word
        for word in words
        if word not in stop_words
    ]

    scored_places = []

    for place in data:

        score = 0

        searchable_text = " ".join([
            place["Place_Name"],
            place["Location"],
            place["Category"],
            place["Description"],
            place["Activities"],
            place["Nearby_Attractions"]
        ]).lower()

        if question_lower in searchable_text:
            score += 10

        for keyword in keywords:

            if keyword in searchable_text:
                score += 2

            if keyword in place["Place_Name"].lower():
                score += 5

            if keyword in place["Category"].lower():
                score += 4

            if keyword in place["Location"].lower():
                score += 4

            if keyword in place["Activities"].lower():
                score += 3

        if score > 0:

            scored_places.append(
                (score, place)
            )

    scored_places.sort(
        key=lambda x: (
            x[0],
            x[1]["Rating"]
        ),
        reverse=True
    )

    return [
        place
        for score, place in scored_places[:8]
    ]


# =========================================================
# CREATE CONTEXT FOR AI
# =========================================================

def create_context(places):

    if not places:
        return "No matching destinations were found in the dataset."

    context = ""

    for place in places:

        context += f"""
Place: {place["Place_Name"]}
Location: {place["Location"]}
Category: {place["Category"]}
Description: {place["Description"]}
Timings: {place["Timings"]}
Entry Fee: {place["Entry_Fee"]}
Best Time: {place["Best_Time_To_Visit"]}
Activities: {place["Activities"]}
How to Reach: {place["How_To_Reach"]}
Nearby Attractions: {place["Nearby_Attractions"]}
Rating: {place["Rating"]}
---
"""

    return context


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🌍 Travel Explorer")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Choose an option",
    [
        "🏠 Home",
        "🔎 Explore Destinations",
        "⭐ Top Rated",
        "🤖 AI Travel Assistant",
        "🗺️ AI Trip Planner"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Explore beautiful destinations across "
    "Telangana and Andhra Pradesh."
)


# =========================================================
# HOME PAGE
# =========================================================

if page == "🏠 Home":

    st.title("✈️ AI Travel Assistant")

    st.markdown(
        """
        ### Explore. Discover. Travel. 🌍

        Your personal travel assistant for discovering
        beautiful places in **Telangana and Andhra Pradesh**.
        """
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    categories = len(
        set(place["Category"] for place in travel_data)
    )

    locations = len(
        set(place["Location"] for place in travel_data)
    )

    with col1:

        st.metric(
            "📍 Places",
            len(travel_data)
        )

    with col2:

        st.metric(
            "🗂️ Categories",
            categories
        )

    with col3:

        st.metric(
            "🌎 Locations",
            locations
        )

    st.markdown("---")

    st.subheader("⭐ Top Rated Places")

    top_places = sorted(
        travel_data,
        key=lambda x: x["Rating"],
        reverse=True
    )[:5]

    for place in top_places:

        st.markdown(
            f"""
            ### {place["Place_Name"]} ⭐ {place["Rating"]}

            {place["Description"]}

            📍 **{place["Location"]}**

            🏷️ **{place["Category"]}**
            """
        )

        st.markdown("---")


# =========================================================
# EXPLORE DESTINATIONS
# =========================================================

elif page == "🔎 Explore Destinations":

    st.title("🔎 Explore Travel Destinations")

    st.write(
        "Discover beautiful places across Telangana "
        "and Andhra Pradesh."
    )

    st.markdown("---")

    search = st.text_input(
        "🔍 Search destinations",
        placeholder="Try: Charminar, Araku, Temple, Beach..."
    )

    col1, col2, col3 = st.columns(3)

    categories = sorted(
        set(place["Category"] for place in travel_data)
    )

    locations = sorted(
        set(place["Location"] for place in travel_data)
    )

    with col1:

        category_filter = st.selectbox(
            "🏷️ Category",
            ["All"] + categories
        )

    with col2:

        location_filter = st.selectbox(
            "📍 Location",
            ["All"] + locations
        )

    with col3:

        rating_filter = st.selectbox(
            "⭐ Minimum Rating",
            [
                "All",
                "4.5+",
                "4.0+",
                "3.5+"
            ]
        )

    filtered_places = travel_data

    if search:

        search_text = search.lower()

        filtered_places = [
            place
            for place in filtered_places
            if (
                search_text in place["Place_Name"].lower()
                or search_text in place["Description"].lower()
                or search_text in place["Category"].lower()
                or search_text in place["Location"].lower()
            )
        ]

    if category_filter != "All":

        filtered_places = [
            place
            for place in filtered_places
            if place["Category"] == category_filter
        ]

    if location_filter != "All":

        filtered_places = [
            place
            for place in filtered_places
            if place["Location"] == location_filter
        ]

    if rating_filter != "All":

        minimum_rating = float(
            rating_filter.replace("+", "")
        )

        filtered_places = [
            place
            for place in filtered_places
            if place["Rating"] >= minimum_rating
        ]

    st.markdown("---")

    st.subheader(
        f"📍 Found {len(filtered_places)} places"
    )

    for i in range(0, len(filtered_places), 3):

        cols = st.columns(3)

        for j, col in enumerate(cols):

            if i + j >= len(filtered_places):
                break

            place = filtered_places[i + j]

            with col:

                st.markdown(
                    f"""
                    <div style="
                        border: 1px solid #ddd;
                        border-radius: 15px;
                        padding: 20px;
                        margin-bottom: 20px;
                        min-height: 250px;
                        box-shadow: 0 4px 10px rgba(0,0,0,0.08);
                    ">

                    <h3>
                        📍 {place["Place_Name"]}
                    </h3>

                    <p>
                        ⭐ <b>{place["Rating"]}</b>
                    </p>

                    <p>
                        {place["Description"]}
                    </p>

                    <p>
                        🏷️ <b>{place["Category"]}</b>
                    </p>

                    <p>
                        📍 {place["Location"]}
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                with st.expander("📖 View Details"):

                    st.write(
                        f"⭐ **Rating:** {place['Rating']}"
                    )

                    st.write(
                        f"🕐 **Timings:** {place['Timings']}"
                    )

                    st.write(
                        f"💰 **Entry Fee:** {place['Entry_Fee']}"
                    )

                    st.write(
                        f"📅 **Best Time:** "
                        f"{place['Best_Time_To_Visit']}"
                    )

                    st.write(
                        f"🎯 **Activities:** "
                        f"{place['Activities']}"
                    )

                    st.write(
                        f"🚗 **How to Reach:** "
                        f"{place['How_To_Reach']}"
                    )

                    st.write(
                        f"📌 **Nearby Attractions:** "
                        f"{place['Nearby_Attractions']}"
                    )


# =========================================================
# TOP RATED
# =========================================================

elif page == "⭐ Top Rated":

    st.title("⭐ Top Rated Destinations")

    st.write(
        "Explore the highest-rated destinations "
        "from our travel database."
    )

    st.markdown("---")

    top_places = sorted(
        travel_data,
        key=lambda x: x["Rating"],
        reverse=True
    )

    for index, place in enumerate(top_places, start=1):

        st.markdown(
            f"""
            ### {index}. {place["Place_Name"]} ⭐ {place["Rating"]}

            📍 **Location:** {place["Location"]}

            🏷️ **Category:** {place["Category"]}

            {place["Description"]}
            """
        )

        with st.expander("📖 View Details"):

            st.write(
                f"🕐 **Timings:** {place['Timings']}"
            )

            st.write(
                f"💰 **Entry Fee:** {place['Entry_Fee']}"
            )

            st.write(
                f"📅 **Best Time:** {place['Best_Time_To_Visit']}"
            )

            st.write(
                f"🎯 **Activities:** {place['Activities']}"
            )

            st.write(
                f"🚗 **How to Reach:** {place['How_To_Reach']}"
            )

            st.write(
                f"📌 **Nearby Attractions:** "
                f"{place['Nearby_Attractions']}"
            )

        st.markdown("---")


# =========================================================
# AI TRAVEL ASSISTANT
# =========================================================

elif page == "🤖 AI Travel Assistant":

    st.title("🤖 AI Travel Assistant")

    st.markdown(
        """
        Ask me about destinations, activities, temples,
        beaches, waterfalls, historical places and more.
        """
    )

    st.markdown("---")

    question = st.text_area(
        "🌍 Ask your travel question",
        placeholder=(
            "Example: Suggest temples to visit near Hyderabad"
        ),
        height=120
    )

    if st.button(
        "🤖 Get Recommendation",
        type="primary"
    ):

        if not question.strip():

            st.warning(
                "Please enter a travel question."
            )

        else:

            relevant_places = find_relevant_places(
                question,
                travel_data
            )

            if relevant_places:

                st.markdown("---")

                st.subheader(
                    "📍 Destinations Found"
                )

                for place in relevant_places[:5]:

                    st.write(
                        f"**{place['Place_Name']}** "
                        f"⭐ {place['Rating']} — "
                        f"{place['Category']}"
                    )

            context = create_context(
                relevant_places
            )

            prompt = f"""
You are an AI Travel Assistant.

Answer the user's travel question using the
destination information provided below.

Only recommend places that are relevant to
the user's question.

Do not invent destination information.

Give a clear and useful answer.

Destination Information:
{context}

User Question:
{question}

Travel Recommendation:
"""

            with st.spinner(
                "🤖 AI is preparing your recommendation..."
            ):

                tokenizer, model = load_model()

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True
                )

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=200,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9
                )

                input_length = (
                    inputs["input_ids"].shape[1]
                )

                generated_tokens = outputs[0][
                    input_length:
                ]

                answer = tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True
                )

            st.markdown("---")

            st.subheader(
                "💡 AI Travel Recommendation"
            )

            st.write(answer)

            if not relevant_places:

                st.info(
                    "I couldn't find a closely matching "
                    "destination in the current dataset. "
                    "Try asking about temples, beaches, "
                    "waterfalls, forts, lakes or other "
                    "destinations in Telangana or Andhra Pradesh."
                )


# =========================================================
# AI TRIP PLANNER
# =========================================================

elif page == "🗺️ AI Trip Planner":

    st.title("🗺️ AI Trip Planner")

    st.write(
        "Create a personalized travel itinerary "
        "using destinations from our travel database."
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        destination = st.text_input(
            "📍 Destination",
            placeholder="Example: Hyderabad"
        )

        days = st.number_input(
            "📅 Number of Days",
            min_value=1,
            max_value=7,
            value=2
        )

    with col2:

        budget = st.number_input(
            "💰 Budget (₹)",
            min_value=500,
            max_value=100000,
            value=3000,
            step=500
        )

        people = st.number_input(
            "👥 Number of People",
            min_value=1,
            max_value=20,
            value=2
        )

    preference = st.selectbox(
        "🎯 Travel Preference",
        [
            "Any",
            "History",
            "Temples",
            "Nature",
            "Waterfalls",
            "Beaches",
            "Photography",
            "Adventure",
            "Wildlife",
            "Culture"
        ]
    )

    st.markdown("---")

    if st.button(
        "🗺️ Create My Trip",
        type="primary",
        use_container_width=True
    ):

        if not destination.strip():

            st.warning(
                "Please enter a destination."
            )

        else:

            destination_text = destination.lower()

            matching_places = []

            for place in travel_data:

                searchable_text = " ".join([
                    place["Place_Name"],
                    place["Location"],
                    place["Category"],
                    place["Description"],
                    place["Activities"],
                    place["Nearby_Attractions"]
                ]).lower()

                location_match = (
                    destination_text in searchable_text
                )

                preference_match = (
                    preference == "Any"
                    or preference.lower()
                    in searchable_text
                )

                if location_match and preference_match:

                    matching_places.append(place)

            # If preference gives no results,
            # search only by destination.

            if not matching_places:

                for place in travel_data:

                    searchable_text = " ".join([
                        place["Place_Name"],
                        place["Location"],
                        place["Category"],
                        place["Description"],
                        place["Activities"],
                        place["Nearby_Attractions"]
                    ]).lower()

                    if destination_text in searchable_text:

                        matching_places.append(place)

            # Sort by rating

            matching_places.sort(
                key=lambda x: x["Rating"],
                reverse=True
            )

            if not matching_places:

                st.error(
                    f"No destinations found for "
                    f"'{destination}'. Try another "
                    "destination such as Hyderabad, "
                    "Vijayawada, Visakhapatnam, Araku, "
                    "Warangal or Tirupati."
                )

            else:

                st.success(
                    f"Found {len(matching_places)} "
                    f"destination(s) for your trip!"
                )

                # -------------------------------------------------
                # TRIP SUMMARY
                # -------------------------------------------------

                st.markdown("---")

                st.subheader("📋 Trip Summary")

                summary_col1, summary_col2, summary_col3, summary_col4 = (
                    st.columns(4)
                )

                with summary_col1:

                    st.metric(
                        "📍 Destination",
                        destination
                    )

                with summary_col2:

                    st.metric(
                        "📅 Days",
                        int(days)
                    )

                with summary_col3:

                    st.metric(
                        "👥 People",
                        int(people)
                    )

                with summary_col4:

                    st.metric(
                        "💰 Budget",
                        f"₹{budget:,.0f}"
                    )

                st.markdown("---")

                # -------------------------------------------------
                # SELECT PLACES
                # -------------------------------------------------

                places_per_day = max(
                    1,
                    len(matching_places) // int(days)
                )

                selected_places = matching_places[
                    :min(
                        len(matching_places),
                        int(days) * 3
                    )
                ]

                # -------------------------------------------------
                # CREATE ITINERARY
                # -------------------------------------------------

                st.subheader(
                    "🗓️ Your Personalized Itinerary"
                )

                place_index = 0

                for day in range(1, int(days) + 1):

                    st.markdown(
                        f"## 📅 Day {day}"
                    )

                    day_places = selected_places[
                        place_index:
                        place_index + 3
                    ]

                    if not day_places:

                        st.info(
                            "No additional destinations "
                            "available for this day."
                        )

                    for place in day_places:

                        st.markdown(
                            f"""
                            ### 📍 {place["Place_Name"]}

                            ⭐ **Rating:** {place["Rating"]}

                            🏷️ **Category:** {place["Category"]}

                            📝 **Description:** {place["Description"]}

                            🕐 **Timings:** {place["Timings"]}

                            💰 **Entry Fee:** {place["Entry_Fee"]}

                            🎯 **Activities:** {place["Activities"]}

                            🚗 **How to Reach:** {place["How_To_Reach"]}

                            📌 **Nearby Attractions:** {place["Nearby_Attractions"]}
                            """
                        )

                        st.markdown("---")

                    place_index += 3

                # -------------------------------------------------
                # BUDGET INFORMATION
                # -------------------------------------------------

                st.subheader("💰 Budget Information")

                estimated_entry_fee = 0

                for place in selected_places:

                    fee_text = str(
                        place["Entry_Fee"]
                    )

                    numbers = re.findall(
                        r"\d+",
                        fee_text
                    )

                    if numbers:

                        estimated_entry_fee += int(
                            numbers[0]
                        )

                estimated_total = (
                    estimated_entry_fee * int(people)
                )

                st.write(
                    f"🎟️ Estimated entry fees for "
                    f"selected places: **₹{estimated_total:,.0f}**"
                )

                st.write(
                    f"💰 Your total trip budget: "
                    f"**₹{budget:,.0f}**"
                )

                if estimated_total <= budget:

                    st.success(
                        "✅ The estimated entry fees "
                        "are within your budget."
                    )

                else:

                    st.warning(
                        "⚠️ Estimated entry fees are "
                        "higher than your selected budget. "
                        "Consider reducing the number of "
                        "paid attractions."
                    )

                # -------------------------------------------------
                # TRAVEL TIPS
                # -------------------------------------------------

                st.markdown("---")

                st.subheader("💡 Travel Tips")

                st.write(
                    "• Check destination timings before visiting."
                )

                st.write(
                    "• Carry drinking water and basic essentials."
                )

                st.write(
                    "• Keep some extra budget for transportation."
                )

                st.write(
                    "• Follow local rules and protect the environment."
                )

                st.write(
                    "• Check weather conditions before travelling."
                )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "🌍 AI Travel Assistant | "
    "Powered by Qwen + LoRA + Streamlit"
)
