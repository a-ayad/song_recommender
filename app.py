import streamlit as st

st.set_page_config(
    page_title="Song Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components

# --- Custom CSS ---
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stExpander { border: 1px solid #e0e0e0; border-radius: 8px; }
    div[data-testid="stSidebar"] { padding-top: 1rem; }
    .match-score { font-size: 0.85rem; padding: 2px 8px; border-radius: 12px; display: inline-block; }
    .match-high { background-color: #d4edda; color: #155724; }
    .match-medium { background-color: #fff3cd; color: #856404; }
    .match-low { background-color: #f8d7da; color: #721c24; }
</style>
""", unsafe_allow_html=True)

# --- Audio features: the 6 original + 3 additional from the dataset ---
CORE_FEATS = ["acousticness", "danceability", "energy", "instrumentalness", "valence", "tempo"]
EXTRA_FEATS = ["speechiness", "liveness", "loudness"]
ALL_FEATS = CORE_FEATS + EXTRA_FEATS

FEATURE_HELP = {
    "acousticness": "How acoustic the track is. 1.0 = highly acoustic, 0.0 = not acoustic.",
    "danceability": "How suitable a track is for dancing based on tempo, rhythm, and beat strength.",
    "energy": "Intensity and activity. Fast, loud, and noisy tracks score high.",
    "instrumentalness": "Whether a track contains no vocals. Values above 0.5 are likely instrumental.",
    "valence": "Musical positiveness. High valence = happy/cheerful, low valence = sad/angry.",
    "tempo": "Estimated tempo in beats per minute (BPM).",
    "speechiness": "Presence of spoken words. Above 0.66 = mostly speech, below 0.33 = music.",
    "liveness": "Detects audience presence. Above 0.8 = very likely a live performance.",
    "loudness": "Overall loudness in decibels (dB). Typical range: -60 to 0 dB.",
}

# --- Mood presets: predefined audio feature profiles ---
MOOD_PRESETS = {
    "Custom": None,
    "Party": {
        "acousticness": 0.1, "danceability": 0.9, "energy": 0.85,
        "instrumentalness": 0.0, "valence": 0.8, "tempo": 128.0,
        "speechiness": 0.1, "liveness": 0.2, "loudness": -5.0,
    },
    "Chill": {
        "acousticness": 0.6, "danceability": 0.5, "energy": 0.3,
        "instrumentalness": 0.2, "valence": 0.5, "tempo": 95.0,
        "speechiness": 0.04, "liveness": 0.1, "loudness": -10.0,
    },
    "Workout": {
        "acousticness": 0.05, "danceability": 0.75, "energy": 0.95,
        "instrumentalness": 0.0, "valence": 0.7, "tempo": 140.0,
        "speechiness": 0.08, "liveness": 0.15, "loudness": -4.0,
    },
    "Focus": {
        "acousticness": 0.7, "danceability": 0.3, "energy": 0.25,
        "instrumentalness": 0.8, "valence": 0.3, "tempo": 100.0,
        "speechiness": 0.03, "liveness": 0.1, "loudness": -15.0,
    },
    "Sad": {
        "acousticness": 0.5, "danceability": 0.35, "energy": 0.3,
        "instrumentalness": 0.05, "valence": 0.15, "tempo": 85.0,
        "speechiness": 0.04, "liveness": 0.1, "loudness": -9.0,
    },
    "Road Trip": {
        "acousticness": 0.2, "danceability": 0.65, "energy": 0.7,
        "instrumentalness": 0.0, "valence": 0.75, "tempo": 115.0,
        "speechiness": 0.05, "liveness": 0.15, "loudness": -6.0,
    },
}

POPULAR_GENRES = [
    "Dance Pop", "Electronic", "Electropop", "Hip Hop", "Indie Rock",
    "Jazz", "K-pop", "Latin", "Latin Pop", "Modern Rock", "Neo Soul",
    "Pop", "Pop Rap", "Pop Rock", "R&B", "Rap", "Rock",
    "Tropical", "Urban Contemporary",
]


@st.cache_data
def load_data():
    """Load and preprocess the Spotify track dataset."""
    df = pd.read_csv("data/filtered_track_df.csv")
    df["genres"] = df.genres.apply(
        lambda x: [i[1:-1] for i in str(x)[1:-1].split(", ")]
    )
    exploded_track_df = df.explode("genres")
    return exploded_track_df


@st.cache_data
def get_all_genres(_df):
    """Extract all unique genres from the dataset, sorted alphabetically."""
    genres = _df["genres"].dropna().unique()
    return sorted([g for g in genres if g and g.strip()])


@st.cache_data
def get_feature_ranges(_df):
    """Compute min/max for each audio feature for normalization reference."""
    ranges = {}
    for feat in ALL_FEATS:
        ranges[feat] = (_df[feat].min(), _df[feat].max())
    return ranges


def recommend_songs(genres, start_year, end_year, test_feat, feature_cols,
                    min_popularity=0, max_popularity=100, top_n=500):
    """Find nearest-neighbor songs using KNN with feature normalization.

    Key improvements over basic KNN:
    - MinMaxScaler normalizes all features to 0-1 so tempo doesn't dominate
    - Returns distance-based similarity scores
    - Supports multiple genres
    - Filters by popularity range

    Returns (uris, audios, names, artists, similarities) for matched songs.
    """
    # Filter by genre(s) and year range
    genre_lower = [g.lower() for g in genres]
    genre_data = exploded_track_df[
        (exploded_track_df["genres"].isin(genre_lower))
        & (exploded_track_df["release_year"] >= start_year)
        & (exploded_track_df["release_year"] <= end_year)
        & (exploded_track_df["popularity"] >= min_popularity)
        & (exploded_track_df["popularity"] <= max_popularity)
    ]

    # Deduplicate by URI (same song can appear in multiple genres)
    genre_data = genre_data.drop_duplicates(subset="uri")

    if genre_data.empty:
        return [], np.array([]), [], [], []

    genre_data = genre_data.sort_values(by="popularity", ascending=False).head(top_n)

    # Normalize features so all contribute equally to distance
    raw_features = genre_data[feature_cols].to_numpy()
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(raw_features)

    # Scale the user's test vector using the same scaler
    test_array = np.array(test_feat).reshape(1, -1)
    scaled_test = scaler.transform(test_array)

    # Fit KNN on normalized features
    neigh = NearestNeighbors(metric="euclidean")
    neigh.fit(scaled_features)

    distances, indices = neigh.kneighbors(
        scaled_test, n_neighbors=len(genre_data), return_distance=True
    )
    distances = distances[0]
    indices = indices[0]

    # Convert distances to similarity scores (0-100%)
    max_dist = distances.max() if distances.max() > 0 else 1.0
    similarities = ((1 - distances / max_dist) * 100).round(1)

    uris = genre_data.iloc[indices]["uri"].tolist()
    audios = genre_data.iloc[indices][CORE_FEATS].to_numpy()
    names = genre_data.iloc[indices]["name"].tolist()
    artists = genre_data.iloc[indices]["artists_name"].tolist()
    return uris, audios, names, artists, similarities


def similarity_badge(score):
    """Return an HTML badge for the similarity score."""
    if score >= 80:
        css_class = "match-high"
    elif score >= 50:
        css_class = "match-medium"
    else:
        css_class = "match-low"
    return f'<span class="match-score {css_class}">{score}% match</span>'


def render_track_card(uri, audio, name, artist, sim_score):
    """Render a single track card with embedded player, similarity, and audio chart."""
    display_name = str(name)[:50] if pd.notna(name) else "Unknown"
    display_artist = str(artist)[:40] if pd.notna(artist) else "Unknown"

    st.markdown(f"**{display_name}**")
    st.caption(display_artist)
    st.markdown(similarity_badge(sim_score), unsafe_allow_html=True)

    embed_html = (
        f'<iframe src="https://open.spotify.com/embed/track/{uri}" '
        f'width="100%" height="352" frameborder="0" '
        f'allowtransparency="true" allow="encrypted-media"></iframe>'
    )
    components.html(embed_html, height=360)

    with st.expander("Audio features"):
        # Radar chart comparing user's desired profile vs actual song
        df = pd.DataFrame(
            dict(r=audio[:5], theta=CORE_FEATS[:5])
        )
        fig = px.line_polar(df, r="r", theta="theta", line_close=True)
        fig.update_traces(fill="toself", fillcolor="rgba(99, 110, 250, 0.2)")
        fig.update_layout(
            height=300,
            margin=dict(l=40, r=40, t=20, b=20),
            polar=dict(radialaxis=dict(range=[0, 1])),
        )
        st.plotly_chart(fig, use_container_width=True)


# --- Load Data ---
exploded_track_df = load_data()
feature_ranges = get_feature_ranges(exploded_track_df)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("🎵 Song Recommender")
    st.markdown("Customize your music preferences below.")
    st.markdown("---")

    # --- Mood Presets ---
    st.subheader("Mood Preset")
    mood = st.selectbox(
        "Start from a mood",
        list(MOOD_PRESETS.keys()),
        help="Pick a mood to auto-fill audio features, or choose Custom to set your own.",
    )
    preset = MOOD_PRESETS[mood]

    # Surprise Me button
    if st.button("🎲 Surprise Me", help="Random genre and audio features"):
        all_genres_list = get_all_genres(exploded_track_df)
        random_genre = np.random.choice(all_genres_list)
        st.session_state["surprise_genre"] = random_genre.title()
        st.session_state["surprise_preset"] = {
            "acousticness": round(np.random.uniform(0, 1), 2),
            "danceability": round(np.random.uniform(0, 1), 2),
            "energy": round(np.random.uniform(0, 1), 2),
            "instrumentalness": round(np.random.uniform(0, 0.5), 2),
            "valence": round(np.random.uniform(0, 1), 2),
            "tempo": round(np.random.uniform(60, 200), 0),
            "speechiness": round(np.random.uniform(0, 0.3), 2),
            "liveness": round(np.random.uniform(0, 0.5), 2),
            "loudness": round(np.random.uniform(-20, -3), 1),
        }
        st.rerun()

    # Apply surprise if active
    if "surprise_preset" in st.session_state:
        preset = st.session_state.pop("surprise_preset")
        mood = "Custom"

    st.markdown("---")

    # --- Genre Selection ---
    st.subheader("Genre")
    use_all_genres = st.toggle("Show all genres", value=False,
                               help="Toggle to see all 600+ genres from the dataset")

    multi_genre = st.toggle("Multi-genre", value=False,
                            help="Select multiple genres to blend recommendations")

    surprise_genre = st.session_state.pop("surprise_genre", None)

    if use_all_genres:
        all_genres = get_all_genres(exploded_track_df)
        display_genres = [g.title() for g in all_genres]
        if multi_genre:
            default_genres = [surprise_genre] if surprise_genre and surprise_genre in display_genres else ["Pop"]
            selected_genres = st.multiselect("Pick genres", display_genres, default=default_genres)
        else:
            default_idx = display_genres.index(surprise_genre) if surprise_genre and surprise_genre in display_genres else (display_genres.index("Pop") if "Pop" in display_genres else 0)
            selected_genres = [st.selectbox("Pick a genre", display_genres, index=default_idx)]
    else:
        if multi_genre:
            default_genres = [surprise_genre] if surprise_genre and surprise_genre in POPULAR_GENRES else ["Pop"]
            selected_genres = st.multiselect("Pick genres", POPULAR_GENRES, default=default_genres)
        else:
            default_idx = POPULAR_GENRES.index(surprise_genre) if surprise_genre and surprise_genre in POPULAR_GENRES else POPULAR_GENRES.index("Pop")
            selected_genres = [st.selectbox("Pick a genre", POPULAR_GENRES, index=default_idx)]

    if not selected_genres:
        selected_genres = ["Pop"]

    st.markdown("---")

    # --- Year Range ---
    st.subheader("Year Range")
    start_year, end_year = st.slider("Release years", 1990, 2019, (2010, 2019))

    st.markdown("---")

    # --- Popularity Filter ---
    st.subheader("Popularity")
    min_pop, max_pop = st.slider(
        "Popularity range",
        0, 100, (0, 100),
        help="Filter by Spotify popularity score. Lower values surface hidden gems.",
    )

    st.markdown("---")

    # --- Audio Features ---
    st.subheader("Audio Features")

    use_extra_features = st.toggle(
        "Advanced features",
        value=False,
        help="Enable speechiness, liveness, and loudness for finer control.",
    )

    acousticness = st.slider("Acousticness", 0.0, 1.0,
                             preset["acousticness"] if preset else 0.5,
                             help=FEATURE_HELP["acousticness"])
    danceability = st.slider("Danceability", 0.0, 1.0,
                             preset["danceability"] if preset else 0.5,
                             help=FEATURE_HELP["danceability"])
    energy = st.slider("Energy", 0.0, 1.0,
                       preset["energy"] if preset else 0.5,
                       help=FEATURE_HELP["energy"])
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0,
                                 preset["instrumentalness"] if preset else 0.0,
                                 help=FEATURE_HELP["instrumentalness"])
    valence = st.slider("Valence", 0.0, 1.0,
                        preset["valence"] if preset else 0.45,
                        help=FEATURE_HELP["valence"])
    tempo = st.slider("Tempo (BPM)", 0.0, 244.0,
                      preset["tempo"] if preset else 118.0,
                      help=FEATURE_HELP["tempo"])

    test_feat = [acousticness, danceability, energy, instrumentalness, valence, tempo]
    feature_cols = list(CORE_FEATS)

    if use_extra_features:
        speechiness = st.slider("Speechiness", 0.0, 1.0,
                                preset["speechiness"] if preset else 0.05,
                                help=FEATURE_HELP["speechiness"])
        liveness = st.slider("Liveness", 0.0, 1.0,
                             preset["liveness"] if preset else 0.15,
                             help=FEATURE_HELP["liveness"])
        loudness = st.slider("Loudness (dB)", -60.0, 0.0,
                             preset["loudness"] if preset else -7.0,
                             help=FEATURE_HELP["loudness"])
        test_feat.extend([speechiness, liveness, loudness])
        feature_cols.extend(EXTRA_FEATS)

    st.markdown("---")

    # --- Display Settings ---
    st.subheader("Display")
    tracks_per_page = st.select_slider("Songs per page", options=[3, 6, 9, 12], value=6)
    num_columns = st.select_slider("Columns", options=[1, 2, 3], value=3)


# --- Get Recommendations ---
uris, audios, names, artists, similarities = recommend_songs(
    selected_genres, start_year, end_year, test_feat, feature_cols,
    min_popularity=min_pop, max_popularity=max_pop,
)

# --- Session state for pagination ---
current_inputs = selected_genres + [start_year, end_year, min_pop, max_pop] + test_feat
if "previous_inputs" not in st.session_state:
    st.session_state["previous_inputs"] = current_inputs
if "start_track_i" not in st.session_state:
    st.session_state["start_track_i"] = 0

if current_inputs != st.session_state["previous_inputs"]:
    st.session_state["start_track_i"] = 0
    st.session_state["previous_inputs"] = current_inputs

# --- Main Content ---
genre_label = ", ".join(selected_genres)
st.title("🎵 Your Recommendations")

if mood != "Custom":
    st.info(f"Mood: **{mood}** — {genre_label}")

if len(uris) == 0:
    st.warning(
        f"No songs found for **{genre_label}** between {start_year}–{end_year} "
        f"with popularity {min_pop}–{max_pop}. Try adjusting your filters."
    )
else:
    total_tracks = len(uris)
    start_i = st.session_state["start_track_i"]
    end_i = min(start_i + tracks_per_page, total_tracks)

    # Info bar
    col_info, col_nav = st.columns([3, 1])
    with col_info:
        st.caption(
            f"Showing songs {start_i + 1}–{end_i} of {total_tracks} "
            f"· **{genre_label}** · {start_year}–{end_year}"
        )
    with col_nav:
        nav_col1, nav_col2, nav_col3 = st.columns(3)
        with nav_col1:
            if st.button("⏮", disabled=(start_i == 0), help="First page"):
                st.session_state["start_track_i"] = 0
                st.rerun()
        with nav_col2:
            if st.button("◀", disabled=(start_i == 0), help="Previous page"):
                st.session_state["start_track_i"] = max(0, start_i - tracks_per_page)
                st.rerun()
        with nav_col3:
            if st.button("▶", disabled=(end_i >= total_tracks), help="Next page"):
                st.session_state["start_track_i"] = end_i
                st.rerun()

    st.markdown("---")

    # Current page tracks
    current_uris = uris[start_i:end_i]
    current_audios = audios[start_i:end_i]
    current_names = names[start_i:end_i]
    current_artists = artists[start_i:end_i]
    current_sims = similarities[start_i:end_i]

    # Render in grid
    cols = st.columns(num_columns)
    for i, (uri, audio, name, artist, sim) in enumerate(
        zip(current_uris, current_audios, current_names, current_artists, current_sims)
    ):
        with cols[i % num_columns]:
            render_track_card(uri, audio, name, artist, sim)

    # Page indicator
    total_pages = (total_tracks + tracks_per_page - 1) // tracks_per_page
    current_page = start_i // tracks_per_page + 1
    st.caption(f"Page {current_page} of {total_pages}")
