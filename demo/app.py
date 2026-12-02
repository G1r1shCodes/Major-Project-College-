"""Plant disease detector: Streamlit demo of the project's best model.

Disease name: the best model whose weights are present (see engine.py: 10-ViT ensemble locally,
one ViT-B on Streamlit Cloud).
Highlight: lesion map from the lesion-supervised EfficientNet-B0 (lesion masks used in training only).
Model code lives in engine.py.

Run from the project root:
    demo\\.venv\\Scripts\\streamlit run demo\\app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from PIL import ImageOps

import engine as E

SAMPLES = E.HERE / "samples"
ACC = E.CFG["test_accuracy"]

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.answer {font-size: 2.1rem; font-weight: 700; line-height: 1.2; margin: 0.2rem 0 0.4rem;}
.muted {color: #8a8a8a; font-size: 0.95rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the models (first time only, up to a minute) ...")
def models():
    return E.load_best(), E.load_lesion()


@st.cache_data
def thumb(file):
    return ImageOps.fit(E.load_image(SAMPLES / file), (256, 256))


def choose(kind, ref=None):
    st.session_state["input"] = (kind, ref)


def nice(name):
    return name[0].upper() + name[1:]


def sureness(p):
    if p >= 0.8:
        return "Very sure"
    if p >= 0.5:
        return "Fairly sure"
    return "Not sure: check the other possibilities"


best, lesion_nets = models()
samples = pd.read_csv(SAMPLES / "samples.csv")

st.title("🌿 Plant Disease Detector")
st.markdown('<p class="muted">Pick a leaf photo. The app names the disease and highlights the '
            'diseased spots. It knows 94 diseases of 34 plants.</p>', unsafe_allow_html=True)

result = st.container()

st.subheader("Choose a leaf photo")
tab_s, tab_u = st.tabs(["Try a sample", "Upload your own"])
with tab_s:
    plant = st.selectbox("Plant", ["All plants"] + sorted(samples.plant.unique()), label_visibility="collapsed")
    shown = samples if plant == "All plants" else samples[samples.plant == plant]
    cols = st.columns(6)
    for i, r in enumerate(shown.itertuples()):
        with cols[i % 6]:
            st.image(thumb(r.file), width="stretch")
            st.button(f"Try · {r.plant}", key=f"s_{r.file}", width="stretch", on_click=choose,
                      args=("sample", r.file))
with tab_u:
    st.file_uploader("A clear photo of one diseased leaf (JPG or PNG)", type=["jpg", "jpeg", "png", "webp"],
                     key="upload", on_change=choose, args=("upload",))

with st.expander("How it works and how accurate it is"):
    st.markdown(f"""
- **Disease name:** {E.CFG['description']}, fine-tuned on PlantSeg. On {ACC['n_full']:,} unseen test photos it names the right disease
  **{ACC['full']:.1%}** of the time, and the right disease is in its top 5 {ACC['top5_full']:.1%} of the time.
  On the {ACC['n_copy_free']:,} test photos with no near-copy in the training data: **{ACC['copy_free']:.1%}**.
- **Highlight:** a smaller model (EfficientNet-B0) that learned to find lesions from hand-drawn
  lesion masks during training. It needs no mask for a new photo.
- **Limits:** it only knows diseased leaves. A healthy leaf or another object still gets one of
  the 94 disease names. It is a research demo, not an agronomist.
- Samples: {len(samples)} unseen test photos (no near-copy in training), up to two diseases per
  plant. They were chosen as sharp, clear photos that the model gets right, so they show what it
  does, not how often it is right; the accuracy figures above come from the whole test set.
""")

kind, ref = st.session_state.get("input", (None, None))
if kind == "upload":
    ref = st.session_state.get("upload")

with result:
    if kind is None or ref is None:
        st.info("👇 Choose a sample photo or upload your own to start.")
    else:
        if kind == "sample":
            img, truth = E.load_image(SAMPLES / ref), samples.set_index("file").loc[ref]
        else:
            img, truth = E.load_image(ref), None
        with st.spinner("Looking at the leaf ..."):
            probs = E.predict(img, best)
            lmap = E.lesion_map(img, lesion_nets)
        order = np.argsort(-probs)
        top, p = E.CLASSES[order[0]], float(probs[order[0]])

        with st.container(border=True):
            left, right = st.columns([1, 1], gap="large")
            with left:
                show = st.toggle("Highlight diseased spots", value=True)
                shown = (E.highlight(img, lmap) if show else img).copy()
                shown.thumbnail((560, 440))          # tall photos must not fill the whole screen
                st.image(shown)
            with right:
                st.markdown(f'<p class="muted">{E.PLANT_OF[top]}</p><p class="answer">{nice(top)}</p>',
                            unsafe_allow_html=True)
                st.progress(p, text=f"{sureness(p)} ({p:.0%})")
                if truth is not None:
                    if truth.disease == top:
                        st.success(f"Right! This sample is **{truth.disease}**.")
                    else:
                        st.error(f"Wrong: this sample is **{truth.disease}**.")
                st.markdown("**Other possibilities**")
                for j in order[1:4]:
                    st.markdown(f"- {nice(E.CLASSES[j])} ({E.PLANT_OF[E.CLASSES[j]]}): {probs[j]:.0%}")
        st.divider()
