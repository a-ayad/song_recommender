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
import plotly.express as px
import streamlit.components.v1 as components

# --- Custom CSS ---
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stExpander { border: 1px solid #e0e0e0; border-radius: 8px; }
    div[data-testid="stSidebar"] { padding-top: 1rem; }
    .song-header { font-size: 1.1rem; font-weight: 600; margin-bottom: 0.2rem; }
    .song-artist { font-size: 0.9rem; color: #888; margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# --- Audio feature descriptions for tooltips ---
FEATURE_HELP = {
    "acousticness": "How acoustic the track is. 1.0 = highly acoustic, 0.0 = not acoustic.",
    "danceability": "How suitable a track is for dancing based on tempo, rhythm, and beat strength.",
    "energy": "Intensity and activity. Fast, loud, and noisy tracks score high.",
    "instrumentalness": "Whether a track contains no vocals. Values above 0.5 are likely instrumental.",
    "valence": "Musical positiveness. High valence = happy/cheerful, low valence = sad/angry.",
    "tempo": "Estimated tempo in beats per minute (BPM).",
}

AUDIO_FEATS = ["acousticness", "danceability", "energy", "instrumentalness", "valence", "tempo"]

# --- Top genres curated from the dataset (covering most songs) ---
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


def n_neighbors_uri_audio(genre, start_year, end_year, test_feat, top_n=500):
    """Find nearest-neighbor songs using KNN on audio features.

    Returns (uris, audios, names, artists) for matched songs.
    """
    genre_lower = genre.lower()
    genre_data = exploded_track_df[
        (exploded_track_df["genres"] == genre_lower)
        & (exploded_track_df["release_year"] >= start_year)
        & (exploded_track_df["release_year"] <= end_year)
    ]

    if genre_data.empty:
        return [], np.array([]), [], []

    genre_data = genre_data.sort_values(by="popularity", ascending=False).head(top_n)

    neigh = NearestNeighbors()
    neigh.fit(genre_data[AUDIO_FEATS].to_numpy())

    n_neighbors = neigh.kneighbors(
        [test_feat], n_neighbors=len(genre_data), return_distance=False
    )[0]

    uris = genre_data.iloc[n_neighbors]["uri"].tolist()
    audios = genre_data.iloc[n_neighbors][AUDIO_FEATS].to_numpy()
    names = genre_data.iloc[n_neighbors]["name"].tolist()
    artists = genre_data.iloc[n_neighbors]["artists_name"].tolist()
    return uris, audios, names, artists


def render_track_card(uri, audio, name, artist):
    """Render a single track card with embedded player and audio feature chart."""
    # Song info
    display_name = str(name)[:50] if pd.notna(name) else "Unknown"
    display_artist = str(artist)[:40] if pd.notna(artist) else "Unknown"
    st.markdown(f"**{display_name}**")
    st.caption(display_artist)

    # Spotify embed
    embed_html = (
        f'<iframe src="https://open.spotify.com/embed/track/{uri}" '
        f'width="100%" height="352" frameborder="0" '
        f'allowtransparency="true" allow="encrypted-media"></iframe>'
    )
    components.html(embed_html, height=360)

    # Audio feature radar chart
    with st.expander("Audio features"):
        df = pd.DataFrame(
            dict(r=audio[:5], theta=AUDIO_FEATS[:5])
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

# --- Sidebar Controls ---
with st.sidebar:
    st.header("🎵 Song Recommender")
    st.markdown("Customize your music preferences below.")
    st.markdown("---")

    # Genre selection
    st.subheader("Genre")
    use_all_genres = st.toggle("Show all genres", value=False,
                               help="Toggle to see all 600+ genres from the dataset")
    if use_all_genres:
        all_genres = get_all_genres(exploded_track_df)
        genre = st.selectbox("Pick a genre", all_genres,
                             index=all_genres.index("pop") if "pop" in all_genres else 0)
        # Capitalize for display consistency
        genre = genre.title() if genre == genre.lower() else genre
    else:
        genre = st.selectbox("Pick a genre", POPULAR_GENRES,
                             index=POPULAR_GENRES.index("Pop"))

    st.markdown("---")

    # Year range
    st.subheader("Year Range")
    start_year, end_year = st.slider(
        "Release years", 1990, 2019, (2010, 2019)
    )

    st.markdown("---")

    # Audio features
    st.subheader("Audio Features")
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5, help=FEATURE_HELP["acousticness"])
    danceability = st.slider("Danceability", 0.0, 1.0, 0.5, help=FEATURE_HELP["danceability"])
    energy = st.slider("Energy", 0.0, 1.0, 0.5, help=FEATURE_HELP["energy"])
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0, help=FEATURE_HELP["instrumentalness"])
    valence = st.slider("Valence", 0.0, 1.0, 0.45, help=FEATURE_HELP["valence"])
    tempo = st.slider("Tempo (BPM)", 0.0, 244.0, 118.0, help=FEATURE_HELP["tempo"])

    st.markdown("---")

    # Display settings
    st.subheader("Display")
    tracks_per_page = st.select_slider(
        "Songs per page", options=[3, 6, 9, 12], value=6
    )
    num_columns = st.select_slider(
        "Columns", options=[1, 2, 3], value=3
    )

# --- Build feature vector and get recommendations ---
test_feat = [acousticness, danceability, energy, instrumentalness, valence, tempo]
uris, audios, names, artists = n_neighbors_uri_audio(genre, start_year, end_year, test_feat)

# --- Session state for pagination ---
current_inputs = [genre, start_year, end_year] + test_feat
if "previous_inputs" not in st.session_state:
    st.session_state["previous_inputs"] = current_inputs
if "start_track_i" not in st.session_state:
    st.session_state["start_track_i"] = 0

if current_inputs != st.session_state["previous_inputs"]:
    st.session_state["start_track_i"] = 0
    st.session_state["previous_inputs"] = current_inputs

# --- Main Content ---
st.title("🎵 Your Recommendations")

if len(uris) == 0:
    st.warning(
        f"No songs found for **{genre}** between {start_year}–{end_year}. "
        "Try a different genre or wider year range."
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
            f"· **{genre}** · {start_year}–{end_year}"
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

    # Render in grid
    cols = st.columns(num_columns)
    for i, (uri, audio, name, artist) in enumerate(
        zip(current_uris, current_audios, current_names, current_artists)
    ):
        with cols[i % num_columns]:
            render_track_card(uri, audio, name, artist)

    # Page indicator
    total_pages = (total_tracks + tracks_per_page - 1) // tracks_per_page
    current_page = start_i // tracks_per_page + 1
    st.caption(f"Page {current_page} of {total_pages}")
