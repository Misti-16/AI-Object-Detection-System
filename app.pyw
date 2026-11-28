
import streamlit as st
import av
import cv2
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(
    page_title="Real-Time Object Detection",
    page_icon="📷",
    layout="wide"
)

st.title("📷 Real-Time Object Detection")
st.write("Detect everyday objects using YOLO11n and your webcam.")

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

class ObjectDetector(VideoProcessorBase):

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        results = model.predict(
            img,
            conf=0.5,
            verbose=False
        )

        annotated = results[0].plot()

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )

st.subheader("Live Webcam Detection")

webrtc_streamer(
    key="object-detection",
    video_processor_factory=ObjectDetector,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.info("Allow camera permission in your browser to start detection.")
