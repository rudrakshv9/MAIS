import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from mais import MAISInference
from mais.artifacts import ensure_artifacts
from mais.video import process_video


st.set_page_config(
    page_title="MAIS | Aircraft Identification",
    page_icon="✈️",
    layout="wide",
)

ARTIFACT_DIR = Path(
    os.environ.get("MAIS_ARTIFACT_DIR", "artifacts")
)

RELEASE_URL = os.environ.get("RELEASE_URL")

if not RELEASE_URL:
    try:
        RELEASE_URL = st.secrets.get("RELEASE_URL")
    except Exception:
        RELEASE_URL = None

RELEASE_URL = RELEASE_URL or (
    "https://github.com/rudrakshv9/MAIS/releases/download/"
    "v1.0.0/MAIS-v1.0.0-artifacts.zip"
)








@st.cache_resource
def load_engine(artifact_dir):
    return MAISInference(
        artifact_dir=artifact_dir,
        image_size=1280,
        detector_confidence=0.25,
        classifier_threshold=0.70,
    )


st.title("Military Aircraft Identification System")
st.caption(
    "Aircraft detection and experimental aircraft-model classification "
    "for aerial imagery and prerecorded video."
)

st.info(
    "Aircraft detection uses a validated oriented-bounding-box model. "
    "Aircraft-model classification is experimental and may return "
    "'Unknown', particularly for overhead imagery."
)

with st.sidebar:
    st.header("Inference settings")
    st.write("Detector confidence: 0.25")
    st.write("Classifier threshold: 0.70")
    st.write("Image size: 1280")
    st.divider()
    st.caption("MAIS v1.0.0")

try:
    resolved_artifact_dir = ensure_artifacts(
        ARTIFACT_DIR,
        RELEASE_URL,
    )
    engine = load_engine(str(resolved_artifact_dir))
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()


image_tab, video_tab = st.tabs(["Image Analysis", "Video Analysis"])

with image_tab:
    st.subheader("Analyze an image")

    image_file = st.file_uploader(
        "Upload an aerial image",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        key="image_upload",
    )

    if image_file is not None:
        image = Image.open(image_file).convert("RGB")

        if st.button("Run aircraft detection", key="run_image"):
            with st.spinner("Analyzing image..."):
                result = engine.predict(image)

            left, right = st.columns(2)

            with left:
                st.image(
                    image,
                    caption="Original image",
                    use_container_width=True,
                )

            with right:
                st.image(
                    result["annotated_image"],
                    caption="Detection results",
                    use_container_width=True,
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Aircraft detected", result["total"])
            m2.metric("Identified", result["identified"])
            m3.metric("Unknown", result["unknown"])

            if result["detections"]:
                st.subheader("Detection details")

                dataframe = pd.DataFrame([
                    {
                        "Detection": index,
                        "Aircraft class": item["predicted_class"],
                        "Detector confidence": round(
                            item["detector_confidence"], 4
                        ),
                        "Classifier confidence": round(
                            item["classifier_confidence"], 4
                        ),
                    }
                    for index, item in enumerate(
                        result["detections"], start=1
                    )
                ])

                st.dataframe(dataframe, use_container_width=True)

                st.download_button(
                    "Download detection CSV",
                    dataframe.to_csv(index=False).encode("utf-8"),
                    file_name="mais_detections.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No aircraft detected in this image.")


with video_tab:
    st.subheader("Analyze a prerecorded video")

    video_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload",
    )

    frame_interval = st.select_slider(
        "Process every Nth frame",
        options=[1, 2, 3, 5, 10],
        value=3,
        help=(
            "Higher values reduce detection frequency. All original "
            "frames remain in the output, with interpolated annotations "
            "between detection passes."
        ),
    )

    if video_file is not None:
        st.video(video_file)

        if st.button("Process video", key="run_video"):
            with tempfile.TemporaryDirectory() as temporary_directory:
                temporary_directory = Path(temporary_directory)

                input_path = temporary_directory / video_file.name
                raw_output_path = (
                    temporary_directory / "mais_annotated_raw.mp4"
                )
                output_path = (
                    temporary_directory / "mais_annotated_h264.mp4"
                )
                csv_path = temporary_directory / "mais_detections.csv"

                input_path.write_bytes(video_file.getvalue())

                try:
                    progress = st.progress(0)
                    status = st.empty()

                    def update_progress(processed, total):
                        if total:
                            fraction = min(processed / total, 1.0)
                            progress.progress(fraction)
                            status.write(
                                f"Analyzing frame "
                                f"{processed:,} of approximately "
                                f"{total:,} sampled frames..."
                            )

                    summary = process_video(
                        engine=engine,
                        video_path=input_path,
                        output_path=raw_output_path,
                        csv_path=csv_path,
                        frame_interval=frame_interval,
                        progress_callback=update_progress,
                    )

                    progress.progress(1.0)
                    status.write(
                        "Inference complete. Encoding browser-compatible video..."
                    )

                    conversion = subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-i", str(raw_output_path),
                            "-i", str(input_path),
                            "-map", "0:v:0",
                            "-map", "1:a?",
                            "-c:v", "libx264",
                            "-preset", "veryfast",
                            "-crf", "23",
                            "-pix_fmt", "yuv420p",
                            "-c:a", "aac",
                            "-b:a", "128k",
                            "-movflags", "+faststart",
                            "-t", str(summary["total_frames"] / summary["fps"]),
                            str(output_path),
                        ],
                        capture_output=True,
                        text=True,
                    )

                    if conversion.returncode != 0:
                        raise RuntimeError(
                            "FFmpeg conversion failed: "
                            + conversion.stderr[-2000:]
                        )

                    video_bytes = output_path.read_bytes()
                    csv_bytes = csv_path.read_bytes()

                    st.success("Video processing completed.")

                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Frames processed",
                        summary["processed_frames"],
                    )
                    m2.metric(
                        "Aircraft detected",
                        summary["total_detections"],
                    )
                    m3.metric(
                        "Identified",
                        summary["identified"],
                    )

                    st.subheader("Annotated video")
                    st.video(video_bytes, format="video/mp4")

                    st.download_button(
                        "Download annotated video",
                        video_bytes,
                        file_name="mais_annotated.mp4",
                        mime="video/mp4",
                    )

                    st.download_button(
                        "Download detection CSV",
                        csv_bytes,
                        file_name="mais_video_detections.csv",
                        mime="text/csv",
                    )

                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")


st.divider()
st.caption(
    "MAIS is a research and portfolio project. Classification predictions "
    "are experimental and should not be treated as authoritative "
    "aircraft identification."
)
