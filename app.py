
import streamlit as st
import pandas as pd
import subprocess
import sys

from pathlib import Path


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "videos" / "input"
OUTPUT_DIR = ROOT / "videos" / "output"

INPUT_VIDEO = INPUT_DIR / "construction_site.mp4"
OUTPUT_VIDEO = OUTPUT_DIR / "ppe_association.mp4"

# Browser-compatible processed video
BROWSER_VIDEO = OUTPUT_DIR / "ppe_browser.mp4"

REPORT_FILE = OUTPUT_DIR / "safety_report.csv"
REPORT_FILE = OUTPUT_DIR / "safety_report.csv"

SCRIPT = ROOT / "src" / "ppe_association.py"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PPE Safety Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #101820;
}

h1, h2, h3 {
    color: #F5F7FA;
}

.metric-card {
    background-color: #1D2935;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #344454;
}

[data-testid="stMetric"] {
    background-color: #1D2935;
    padding: 15px;
    border-radius: 10px;
}

[data-testid="stSidebar"] {
    background-color: #17232E;
}

.success-text {
    color: #22C55E;
}

.warning-text {
    color: #F59E0B;
}

.danger-text {
    color: #EF4444;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SESSION STATE
# =====================================================

if "analysis_completed" not in st.session_state:
    st.session_state.analysis_completed = False

if "processing_log" not in st.session_state:
    st.session_state.processing_log = ""

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# =====================================================
# 5. HEADER
# =====================================================

st.title("🦺 Safety Compilance Monitoring System")

st.divider()


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.header("🦺 PPE Monitor")

    st.write("Navigation")

    page = st.radio(
        "Select Section",
        [
            "Dashboard",
            "Video Analysis",                        
        ]
    )


# =====================================================
# 7. HELPER FUNCTIONS
# =====================================================

def clear_previous_results():

    for file_path in [
        OUTPUT_VIDEO,
        BROWSER_VIDEO,
        REPORT_FILE
    ]:

        if file_path.exists():
            file_path.unlink()


def run_ppe_analysis():

    if not SCRIPT.exists():
        st.error(f"Detection script not found: {SCRIPT}")
        return False

    if not INPUT_VIDEO.exists():
        st.error("Input video does not exist.")
        return False

    clear_previous_results()

    progress = st.progress(0)
    status = st.empty()

    status.info("Initializing PPE detection...")

    try:

        progress.progress(10)

        result = subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        progress.progress(90)

        st.session_state.processing_log = (
            result.stdout + "\n" + result.stderr
        )

        if result.returncode != 0:

            status.error("PPE analysis failed.")

            with st.expander("View error details", expanded=True):
                st.code(st.session_state.processing_log)

            progress.empty()

            return False


        if not OUTPUT_VIDEO.exists():
            status.error("Processed video was not generated.")
            progress.empty()
            return False

        status.info("Converting video for browser playback...")

        # Convert OpenCV output to browser-compatible MP4
        try:
            convert_video_for_browser(
                OUTPUT_VIDEO,
                BROWSER_VIDEO
            )

        except Exception as error:
            status.error(f"Video conversion failed: {error}")
            progress.empty()
            return False

        if not REPORT_FILE.exists():
            status.error("Safety report CSV was not generated.")
            progress.empty()
            return False

        df = pd.read_csv(REPORT_FILE)

        required_columns = [
            "worker_id",
            "helmet_status",
            "vest_status",
            "overall_status"
        ]

        if not all(column in df.columns for column in required_columns):
            status.error("Safety report has missing columns.")
            progress.empty()
            return False

        progress.progress(100)

        status.success("PPE analysis completed successfully!")

        st.session_state.analysis_completed = True

        return True
    
    except Exception as error:

        status.error(f"Unexpected error: {error}")
        progress.empty()

        return False


def load_report():

    if not REPORT_FILE.exists():
        return None

    try:
        return pd.read_csv(REPORT_FILE)

    except Exception as error:
        st.error(f"Could not read safety report: {error}")
        return None


def calculate_compliance(df, column):

    verified = df[df[column].isin(["PRESENT", "MISSING"])]

    if verified.empty:
        return 0.0

    present = (verified[column] == "PRESENT").sum()

    return (present / len(verified)) * 100

####


def convert_video_for_browser(input_path, output_path):

    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_exe,
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "128k",
        str(output_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Video conversion failed:\n" + result.stderr[-3000:]
        )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Converted video is empty.")

    return output_path

# =====================================================
# 8. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.header("📊 Safety Dashboard")

    df = load_report() if st.session_state.analysis_completed else None

    if df is None:

        st.info(
            "No analysis results available. "
            "Go to Video Analysis and upload a construction-site video."
        )

    else:

        total = len(df)

        safe = (df["overall_status"] == "SAFE").sum()

        violations = (
            df["overall_status"] == "VIOLATION"
        ).sum()

        unknown = (
            df["overall_status"] == "UNKNOWN"
        ).sum()

        helmet_compliance = calculate_compliance(
            df, "helmet_status"
        )

        vest_compliance = calculate_compliance(
            df, "vest_status"
        )

        # Worker metrics
        st.subheader("👷 Worker Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Workers", total)
        col2.metric("Safe Workers", safe)
        col3.metric("Violations", violations)
        col4.metric("Unknown", unknown)

        st.divider()

        # PPE compliance
        st.subheader("🦺 PPE Compliance")

        col1, col2 = st.columns(2)

        col1.metric(
            "Helmet Compliance",
            f"{helmet_compliance:.2f}%"
        )

        col2.metric(
            "Vest Compliance",
            f"{vest_compliance:.2f}%"
        )

        chart_data = pd.DataFrame({
            "PPE": ["Helmet", "Vest"],
            "Compliance (%)": [
                helmet_compliance,
                vest_compliance
            ]
        })

        st.bar_chart(
            chart_data,
            x="PPE",
            y="Compliance (%)",
            y_min=0,
            y_max=100
        )

        st.divider()

        # Worker status distribution
        st.subheader("📈 Worker Status Distribution")

        status_data = (
            df["overall_status"]
            .value_counts()
            .reindex(
                ["SAFE", "VIOLATION", "UNKNOWN"],
                fill_value=0
            )
        )

        st.bar_chart(status_data)

        st.divider()

        # Recent worker data
        st.subheader("👷 Worker Overview")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 9. VIDEO ANALYSIS PAGE
# =====================================================

elif page == "Video Analysis":

    st.header("🎥 Construction Site Video Analysis")

    st.write(
        "Upload a construction-site video to detect workers "
        "and monitor their PPE compliance."
    )

    uploaded_file = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov"],
        key="video_uploader"
    )

    if uploaded_file is not None:

        # Detect when a new video is uploaded
        if (
            st.session_state.uploaded_filename
            != uploaded_file.name
        ):

            st.session_state.uploaded_filename = uploaded_file.name

            st.session_state.analysis_completed = False

        st.subheader("Original Video")

        st.video(uploaded_file)

        if st.button(
            "🚀 Start PPE Safety Analysis",
            use_container_width=True
        ):

            # Save uploaded video
            with open(INPUT_VIDEO, "wb") as file:
                file.write(uploaded_file.getbuffer())

            st.session_state.analysis_completed = False

            with st.spinner(
                "Analyzing video using YOLO and ByteTrack..."
            ):

                success = run_ppe_analysis()

            if success:
                st.balloons()

                st.success(
                    "Analysis completed! "
                    "Visit Dashboard to view the results."
                )

    
# =====================================================
# PROCESSED VIDEO - SAME WINDOW PLAYBACK
# =====================================================

if (
    st.session_state.analysis_completed
    and BROWSER_VIDEO.exists()
):

    st.divider()

    st.subheader("🎬 Processed PPE Detection Video")

    st.success("Your video is ready!")

    # Display processed video directly in Streamlit
    video_bytes = BROWSER_VIDEO.read_bytes()

    st.video(
        video_bytes,
        format="video/mp4"
    )

    st.caption(
        "The processed video is displayed directly "
        "in this application."
    )

    # Processing logs
    if st.session_state.processing_log:

        with st.expander("View Processing Logs"):

            st.code(
                st.session_state.processing_log
            )


# =====================================================
# 10. WORKER REPORT PAGE
# =====================================================

elif page == "Worker Reports":

    st.header("📋 Worker Safety Reports")

    df = load_report() if st.session_state.analysis_completed else None

    if df is None:

        st.info("No worker report available. Run video analysis first.")

    else:

        # Filter
        status_options = [
            "All",
            "SAFE",
            "VIOLATION",
            "UNKNOWN"
        ]

        selected_status = st.selectbox(
            "Filter by overall status",
            status_options
        )

        if selected_status == "All":
            filtered_df = df.copy()

        else:
            filtered_df = df[
                df["overall_status"] == selected_status
            ]

        st.write(
            f"Showing {len(filtered_df)} of {len(df)} tracked workers."
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # CSV Download
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Worker Report (CSV)",
            data=csv_data,
            file_name="PPE_Safety_Report.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# 11. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.header("ℹ️ About PPE Safety Detector")

    st.write("""
    PPE Safety Detector is an AI-powered computer vision
    project designed to monitor personal protective equipment
    compliance at construction sites.

    The system uses object detection and multi-object tracking
    to identify workers and associate PPE detections with them.
    """)

    st.subheader("Core Features")

    st.markdown("""
    - Helmet detection
    - Safety vest detection
    - Missing PPE identification
    - Worker tracking
    - Worker-wise PPE association
    - Safety analytics
    - CSV report generation
    """)

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "YOLO",
            "ByteTrack",
            "OpenCV",
            "Pandas",
            "Streamlit"
        ],
        "Purpose": [
            "Programming language",
            "Object detection",
            "Worker tracking",
            "Video processing",
            "Data analysis",
            "Dashboard development"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.caption(
        "PPE Safety Detector | Computer Vision & Machine Learning Project"
    )
