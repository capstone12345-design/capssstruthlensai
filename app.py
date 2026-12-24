import streamlit as st
from PIL import Image
from detector import detect_image

st.set_page_config(
    page_title="TruthLensAI",
    page_icon="🔎",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080c14 0%, #11172a 55%, #17102b 100%);
    color: #f4f6ff;
}
h1, h2, h3, p, label { color: #f4f6ff !important; }
.main .block-container { max-width: 1100px; padding-top: 2rem; }
.panel {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(180,190,255,0.18);
    border-radius: 16px;
    padding: 20px;
    min-height: 260px;
}
.small-note { color: #b8c1dc !important; font-size: 0.92rem; }
div.stButton > button {
    background: #536dfe;
    color: white;
    border: 0;
    border-radius: 10px;
    padding: 0.55rem 1rem;
    font-weight: 600;
}
div.stButton > button:hover { background: #4057e8; color: white; }
</style>
""", unsafe_allow_html=True)

st.title("🔎 TruthLensAI")
st.write("Check whether an image is likely to be AI-generated or a real photograph.")
st.markdown(
    '<p class="small-note">An AI detector can make mistakes. Treat the result as an estimate, not proof.</p>',
    unsafe_allow_html=True
)

if "scan_result" not in st.session_state:
    st.session_state.scan_result = None

left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="For best performance, use an image under 5 MB."
    )

    image = None
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Image ready to scan", use_container_width=True)
        except Exception:
            st.error("This image could not be opened. Please choose another file.")

    scan_clicked = st.button(
        "Scan Image",
        disabled=(image is None),
        use_container_width=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("📊 Scan Result")

    if scan_clicked and image is not None:
        with st.spinner("Checking the image..."):
            try:
                st.session_state.scan_result = detect_image(image)
            except Exception as error:
                st.session_state.scan_result = {
                    "error": str(error)
                }

    result = st.session_state.scan_result
    if result is None:
        st.info("Your result will appear here after scanning.")
    elif "error" in result:
        st.error("The detector could not complete the scan.")
        st.caption(result["error"])
    else:
        st.markdown(f"### {result['label']}")
        st.metric("Model score", f"{result['confidence'] * 100:.1f}%")
        st.progress(float(result["confidence"]))
        st.caption(
            "This percentage is the model's confidence in its selected label, "
            "not a guarantee that the prediction is correct."
        )

    if st.button("Clear Result", use_container_width=True):
        st.session_state.scan_result = None
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

st.divider()
st.subheader("How it works")
step1, step2, step3 = st.columns(3)
with step1:
    st.markdown("**1. Upload**")
    st.write("Choose a JPG, PNG or WEBP image.")
with step2:
    st.markdown("**2. Scan**")
    st.write("The AI model examines the image.")
with step3:
    st.markdown("**3. Review**")
    st.write("See the estimated result and confidence.")

st.caption("TruthLensAI is a student project. Results may be incorrect, especially for edited or heavily compressed images.")
