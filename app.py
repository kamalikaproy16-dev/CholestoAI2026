
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import io
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from matplotlib import cm

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Image as PDFImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/cholestoai_final.keras"
CLASS_PATH = BASE_DIR / "class_names.json"

METRICS_PATH = BASE_DIR / "assets/classwise_metrics.csv"
CM_PATH = BASE_DIR / "assets/confusion_matrix.csv"

st.set_page_config(
    page_title="CholestoAI",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_class_names():

    with open(CLASS_PATH, "r") as f:
        return json.load(f)


model = load_model()
CLASS_NAMES = load_class_names()


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    image = image.convert("RGB").resize((224, 224))

    array = np.asarray(image).astype(np.float32)

    processed = tf.keras.applications.mobilenet_v2.preprocess_input(
        array.copy()
    )

    return image, tf.expand_dims(processed, axis=0)


# --------------------------------------------------
# GRAD-CAM
# --------------------------------------------------

def generate_gradcam(input_tensor):

    backbone = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    feature_extractor = tf.keras.Model(
        inputs=backbone.input,
        outputs=backbone.get_layer("out_relu").output
    )

    backbone_index = model.layers.index(backbone)

    head_layers = [
        layer for layer in model.layers[backbone_index + 1:]
        if not isinstance(layer, tf.keras.layers.InputLayer)
    ]

    with tf.GradientTape() as tape:

        features = feature_extractor(
            input_tensor,
            training=False
        )

        tape.watch(features)

        output = features

        for layer in head_layers:
            output = layer(output, training=False)

        class_index = tf.argmax(output[0])
        score = output[:, class_index]

    gradients = tape.gradient(score, features)

    if gradients is None:
        raise RuntimeError("Grad-CAM gradients could not be calculated.")

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    heatmap = tf.reduce_sum(
        features[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    )

    return heatmap.numpy().squeeze()


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def create_overlay(original, heatmap):

    heatmap_rgb = cm.jet(heatmap)[..., :3]

    heatmap_rgb = (heatmap_rgb * 255).astype(np.uint8)

    overlay = (
        0.60 * np.asarray(original).astype(np.float32)
        + 0.40 * heatmap_rgb.astype(np.float32)
    )

    return Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    )


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

def create_pdf(original, overlay, predicted, probabilities):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph("CholestoAI - Image Analysis Report", styles["Title"])
    )

    story.append(Spacer(1, 16))

    story.append(
        Paragraph(
            "Research prototype output. This report is not a clinical diagnosis.",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 16))

    story.append(
        Paragraph(
            f"Predicted class: <b>{predicted}</b>",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 10))

    data = [["Class", "Model probability (%)"]]

    for name, probability in zip(CLASS_NAMES, probabilities):
        data.append([name, f"{probability * 100:.2f}%"])

    table = Table(data)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    image_buffer = io.BytesIO()
    original.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    overlay_buffer = io.BytesIO()
    overlay.save(overlay_buffer, format="PNG")
    overlay_buffer.seek(0)

    story.append(
        Paragraph("Original image", styles["Heading2"])
    )

    story.append(
        PDFImage(image_buffer, width=220, height=220)
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph("Grad-CAM overlay", styles["Heading2"])
    )

    story.append(
        PDFImage(overlay_buffer, width=220, height=220)
    )

    doc.build(story)

    buffer.seek(0)

    return buffer


# --------------------------------------------------
# WEBSITE HEADER
# --------------------------------------------------

st.title("🩺 CholestoAI")

st.subheader(
    "AI-Assisted Otoscopic Image Analysis"
)

st.caption(
    "A research prototype for three-class classification "
    "of otoscopic images."
)

st.warning(
    "Research use only. This model is not clinically validated "
    "and must not be used to diagnose, rule out, or guide treatment."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Analysis",
        "Model Performance",
        "About"
    ]
)


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.header("Welcome to CholestoAI")

    st.write(
        "Upload an otoscopic image to explore the model's "
        "three-class prediction and Grad-CAM visualization."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification classes", "3")
    col2.metric("Model architecture", "MobileNetV2")
    col3.metric("Input resolution", "224 × 224")

    st.markdown("### Supported categories")

    for name in CLASS_NAMES:
        st.write("•", name)


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

elif page == "Image Analysis":

    st.header("Otoscopic Image Analysis")

    uploaded_file = st.file_uploader(
        "Upload an otoscopic image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        try:

            uploaded_image = Image.open(uploaded_file)

            original, input_tensor = preprocess_image(
                uploaded_image
            )

            st.subheader("Uploaded image")
            st.image(original, width=400)

            with st.spinner("Analyzing image..."):

                probabilities = model.predict(
                    input_tensor,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = CLASS_NAMES[predicted_index]

                heatmap = generate_gradcam(input_tensor)

                overlay = create_overlay(
                    original,
                    heatmap
                )

            st.success("Model inference completed.")

            st.subheader("Prediction")

            st.metric(
                "Predicted class",
                predicted_class
            )

            st.caption(
                "The percentages below are model probabilities, "
                "not calibrated clinical confidence estimates."
            )

            for name, probability in zip(
                CLASS_NAMES,
                probabilities
            ):

                st.write(
                    f"**{name}: {probability * 100:.2f}%**"
                )

                st.progress(
                    float(probability)
                )

            st.divider()

            st.subheader("Grad-CAM Explainability")

            col1, col2 = st.columns(2)

            col1.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                clamp=True,
                use_container_width=True
            )

            col2.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

            pdf = create_pdf(
                original,
                overlay,
                predicted_class,
                probabilities
            )

            st.download_button(
                "Download PDF Analysis Report",
                data=pdf,
                file_name="CholestoAI_Report.pdf",
                mime="application/pdf"
            )

        except Exception as error:

            st.error(
                f"Image analysis failed: {error}"
            )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance Dashboard")

    # Load the confusion matrix first so overall accuracy is calculated
    # from the actual evaluation results rather than hardcoded values.
    cm_df = None

    if CM_PATH.exists():
        try:
            cm_df = pd.read_csv(CM_PATH, index_col=0)
            cm_df = cm_df.apply(pd.to_numeric, errors="coerce").fillna(0)

            if cm_df.empty or cm_df.shape[0] != cm_df.shape[1]:
                st.warning(
                    "The confusion matrix must be a non-empty square matrix. "
                    "Overall accuracy could not be calculated."
                )
                cm_df = None

        except Exception as error:
            st.error(f"Could not read the confusion matrix: {error}")
            cm_df = None

    # Overall accuracy = sum of correct predictions / total test images.
    if cm_df is not None:
        total_correct = int(np.trace(cm_df.to_numpy()))
        total_samples = int(cm_df.to_numpy().sum())

        if total_samples > 0:
            overall_accuracy = (total_correct / total_samples) * 100

            st.subheader("Overall Model Accuracy")

            col1, col2, col3 = st.columns(3)
            col1.metric("Overall Accuracy", f"{overall_accuracy:.2f}%")
            col2.metric("Correct Predictions", f"{total_correct}")
            col3.metric("Total Test Images", f"{total_samples}")

            st.progress(min(max(overall_accuracy / 100, 0.0), 1.0))
        else:
            st.warning(
                "The confusion matrix contains no test samples, "
                "so accuracy cannot be calculated."
            )
    else:
        st.info(
            "Overall accuracy is unavailable because the confusion matrix "
            "could not be loaded. Check that assets/confusion_matrix.csv "
            "exists in the GitHub repository."
        )

    # Class-wise metrics
    if METRICS_PATH.exists():

        try:
            metrics_df = pd.read_csv(METRICS_PATH)

            st.subheader("Class-wise evaluation metrics")
            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as error:
            st.error(f"Could not read the class-wise metrics: {error}")

    else:
        st.info("Class-wise metrics file not found.")

    # Confusion matrix visualization
    if cm_df is not None:

        st.subheader("Confusion Matrix")

        fig, ax = plt.subplots(figsize=(8, 6))

        matrix_image = ax.imshow(
            cm_df.values,
            cmap="Blues"
        )

        ax.set_xticks(range(len(cm_df.columns)))
        ax.set_yticks(range(len(cm_df.index)))

        ax.set_xticklabels(
            cm_df.columns,
            rotation=25,
            ha="right"
        )

        ax.set_yticklabels(cm_df.index)

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title("Confusion Matrix")

        # Write the count inside each cell.
        for i in range(cm_df.shape[0]):
            for j in range(cm_df.shape[1]):
                ax.text(
                    j,
                    i,
                    str(int(cm_df.iloc[i, j])),
                    ha="center",
                    va="center"
                )

        fig.colorbar(matrix_image, ax=ax)
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Confusion matrix visualization is unavailable.")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About":

    st.header("About CholestoAI")

    st.write(
        """
        CholestoAI is an academic research prototype exploring
        deep-learning-based classification of otoscopic images.

        Model architecture: MobileNetV2

        Input: RGB otoscopic image

        Output classes:
        - Central Perforation
        - Cholesteatoma
        - Normal Tympanic Membrane

        Explainability: Gradient-weighted Class Activation Mapping
        (Grad-CAM).
        """
    )

    st.warning(
        "Performance metrics reflect the supplied test dataset "
        "and do not establish clinical effectiveness."
    )

    st.divider()
    st.subheader("Project Development & Acknowledgements")

    st.markdown(
        """
        **Developed by: Srinidhi Roy**


        Conceptualisation, website design and development, Streamlit
        application integration, deep-learning model implementation,
        and project presentation.


        **Medical Guidance & Dataset Support: Dr. Kamalika P. Roy**


        Dataset provision, medical domain guidance, and medical review
        and confirmation of the otoscopic image categories used in this
        research.


        **Research scope**


        CholestoAI explores deep-learning-based classification of
        otoscopic images into Central Perforation, Cholesteatoma, and
        Normal Tympanic Membrane categories. The application includes
        image prediction, Grad-CAM visualisation, model-performance
        reporting, and downloadable analysis reports.
        """
    )

st.divider()

st.caption(
    "CholestoAI | Academic Research Prototype"
)
