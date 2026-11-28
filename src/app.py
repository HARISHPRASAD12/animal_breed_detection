from __future__ import annotations

import csv
import hashlib
import json
from io import BytesIO, StringIO
from pathlib import Path

import cv2
import streamlit as st

from detector import MODEL_PATH, CattleDetector, annotate
from health import PREDICTION_MODEL, classify_crops, SKIN_MODEL, indicator_scores, load_health_model, skin_result
from photo_upload import InvalidPhoto, read_photo

VISIBLE_SIGNS = ("Skin mark or wound", "Visible swelling", "Eye or nasal discharge")
UI_DIR = Path(__file__).resolve().parent / "ui"
MAX_SCREENED_CATTLE = 50


@st.cache_resource
def load_detector() -> CattleDetector:
    return CattleDetector()


@st.cache_resource
def cached_health_model(path, modified_ns):
    return load_health_model(path)


def screen_images(path, images):
    return indicator_scores(cached_health_model(path, path.stat().st_mtime_ns), images)


st.set_page_config(
    page_title="Cattle Detection and Health Screening",
    page_icon=":material/document_scanner:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html(UI_DIR / "fieldscan.css")
intro = st.empty()
intro.html("""
    <section class="fieldscan-hero" aria-labelledby="fieldscan-title">
        <div class="fieldscan-hero__inner">
            <div class="fieldscan-brand"><span aria-hidden="true"></span>Animal<span class="fieldscan-brand__accent">AI</span></div>
            <div class="fieldscan-hero__copy">
                <h1 id="fieldscan-title">Cattle detection<br>and health screening.</h1>
                <p>Upload a photo to locate cattle and document visible health signs for each animal.</p>
                <a class="fieldscan-cta" href="#upload-photo">Upload a photo <span aria-hidden="true">↓</span></a>
            </div>
        </div>
        <aside class="fieldscan-guide" aria-label="Photo tips">
            <h2>For a clearer scan</h2>
            <ul>
                <li>Use even light and avoid deep shadows.</li>
                <li>Keep the animals in view.</li>
                <li>Choose a sharp photo.</li>
            </ul>
        </aside>
    </section>
""")

with st.container(border=True, key="upload-panel"):
    st.header("Add cattle photos", anchor="upload-photo")
    source_mode = st.segmented_control(
        "Photo source", ["Choose file", "Use camera"], default="Choose file",
        required=True, label_visibility="collapsed", width="stretch",
    )
    if source_mode == "Use camera":
        capture = st.camera_input("Take a cattle photo")
        uploads = [capture] if capture else []
        st.caption("Camera capture requires HTTPS or localhost and camera permission. You can also choose a saved photo.")
    else:
        uploads = st.file_uploader(
            "Choose one or more photos", accept_multiple_files=True, type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
    with st.popover("Detection settings", icon=":material/tune:"):
        threshold = st.slider(
            "Minimum detection score", 0.10, 0.90, 0.35, 0.05,
            help="Lower values may find more cattle and can also increase false detections.",
        )

if not uploads:
    st.stop()

if not MODEL_PATH.is_file():
    st.error("The cattle detection model is missing.")
    st.stop()

scan_cache = st.session_state.setdefault("photo_scans", {})
photo_reviews = st.session_state.setdefault("photo_reviews", {})
photo_ids = [hashlib.sha256(file.getbuffer()).hexdigest() for file in uploads]
active_ids = set(photo_ids)
for cache in (scan_cache, photo_reviews):
    for old_id in cache.keys() - active_ids:
        del cache[old_id]

version = (threshold, MODEL_PATH.stat().st_mtime_ns)
valid = []
with st.spinner("Checking cattle photos..."):
    for index, (file, file_id) in enumerate(zip(uploads, photo_ids)):
        try:
            if file_id not in scan_cache or scan_cache[file_id][0] != version:
                photo = read_photo(file)
                boxes, soft = load_detector().detect_photo(photo, threshold)
                scan_cache[file_id] = (version, boxes, soft)
                del photo
            valid.append(index)
        except (InvalidPhoto, cv2.error) as error:
            reason = str(error) if isinstance(error, InvalidPhoto) else "Image processing failed."
            st.error(f"{file.name}: {reason}")

if not valid:
    st.stop()

def photo_label(index):
    count = len(scan_cache[photo_ids[index]][1])
    return f"{index + 1}. {uploads[index].name} ({count} detected)"

index = st.selectbox("Photo to review", valid, format_func=photo_label) if len(valid) > 1 else valid[0]
image_id = photo_ids[index]
image = read_photo(uploads[index])
_, detections, soft = scan_cache[image_id]
if soft:
    st.info("This photo has low detail. Breed and skin signs may be hard to judge. Use a closer, sharper photo to confirm the result.")

if len(detections) > MAX_SCREENED_CATTLE:
    detections = sorted(detections, key=lambda detection: detection.score, reverse=True)[:MAX_SCREENED_CATTLE]
    st.info(f"Showing the {MAX_SCREENED_CATTLE} highest-scoring detections. Use closer photos to review more cattle.")

review_links = (
    '<a href="#health-review">Review animals</a><a href="#screening-records">Records and exports</a>'
    if detections else ""
)
intro.html(f"""
    <nav class="fieldscan-nav" aria-label="Photo workspace">
        <strong>AnimalAI</strong>
        <a href="#upload-photo">Change photo</a>
        <a href="#detection-preview">Preview</a>
        {review_links}
    </nav>
""")

result = annotate(image, detections)
with st.container(border=True, key="preview-panel"):
    st.header("Detection preview", anchor="detection-preview")
    if detections:
        count = len(detections)
        st.badge(f"{count} {'animal' if count == 1 else 'animals'} detected", color="yellow")
    else:
        st.info("No cattle detected at the selected threshold.")
    st.image(result, width="stretch", alt=f"Uploaded photo with {len(detections)} cattle detections")

if detections:
    st.header("Health screening", anchor="health-review")
    st.caption("Review visible signs in the photo. Consult a veterinarian for health concerns.")
    predictions = ["Model unavailable"] * len(detections)
    if SKIN_MODEL.is_file():
        try:
            with st.spinner("Screening cattle for visible skin abnormalities..."):
                scores = [
                    score for start in range(0, len(detections), 16)
                    for score in screen_images(
                        SKIN_MODEL, [image.crop(detection.box) for detection in detections[start:start + 16]],
                    )
                ]
            predictions = [skin_result(score) for score in scores]
        except (ImportError, OSError, RuntimeError, ValueError):
            st.warning("Automatic skin screening could not run. You can still record observations.")

    try:
        metadata_path = PREDICTION_MODEL.with_suffix(".json")
        model_version = PREDICTION_MODEL.stat().st_mtime_ns
        estimate_key = (image_id, tuple(item.box for item in detections), model_version, metadata_path.stat().st_mtime_ns)
        if st.session_state.get("estimate_key") != estimate_key:
            with st.spinner("Estimating breed and screening for lumpy skin disease..."):
                model = cached_health_model(PREDICTION_MODEL, model_version)
                metadata = json.loads(metadata_path.read_text())
                breeds = metadata["breed"]["classes"]
                estimates = []
                for start in range(0, len(detections), 16):
                    crops = [image.crop(item.box) for item in detections[start:start + 16]]
                    estimates.extend(classify_crops(model, crops, breeds))
                st.session_state.estimates = estimates
                st.session_state.estimate_key = estimate_key
        estimates = st.session_state.estimates
    except (ImportError, OSError, ValueError, KeyError, RuntimeError):
        st.warning("Breed and disease predictions are unavailable. You can still record and export observations.")
        estimates = [{"Breed estimate": "Unavailable", "Breed score (%)": None,
                      "Lumpy skin screening": "Unavailable", "Lumpy class score (%)": None}
                     for _ in detections]

    selected = st.selectbox(
        "Animal to review", range(len(detections)), format_func=lambda index: f"Cattle {index + 1}",
        key=f"review-{image_id}-{len(detections)}",
    )
    box = detections[selected].box
    reviews = photo_reviews.setdefault(image_id, {})
    photo_column, review_column = st.columns([1, 1.25], gap="medium")
    with photo_column:
        st.image(image.crop(box), width="stretch", alt=f"Cropped photo of cattle {selected + 1}")
        estimate = estimates[selected]
        st.write(f"**Breed estimate** · {estimate['Breed estimate']}")
        st.write(f"**Disease screening** · {estimate['Lumpy skin screening']}")
        if estimate["Breed score (%)"] is not None:
            st.caption(f"Breed model score {estimate['Breed score (%)']:.1f}% · "
                       f"Lumpy skin disease class score {estimate['Lumpy class score (%)']:.1f}%")
        st.caption("Research model covering five breeds and one disease. A veterinarian must confirm suspected cases.")
        if predictions[selected] != "Model unavailable":
            st.caption(f"Skin screening — {predictions[selected]}")

    options = ("Unsure or obscured", "Visible", "None observed")
    with review_column.form(f"signs-{image_id}-{box}"):
        st.subheader(f"Observations for cattle {selected + 1}")
        previous = reviews.get(box, {})
        observation = {
            sign: st.selectbox(sign, options, index=options.index(previous.get(sign, options[0])))
            for sign in VISIBLE_SIGNS
        }
        if st.form_submit_button("Save observations", type="primary", icon=":material/check:"):
            reviews[box] = observation
            st.success("Observations saved for this photo.")

    st.header("Screening records", anchor="screening-records")
    rows = [
        {"Cattle": index, "Score (%)": round(detection.score * 100, 1),
         "Left": detection.box[0], "Top": detection.box[1],
         "Right": detection.box[2], "Bottom": detection.box[3],
         **estimates[index - 1],
         **({"Automatic skin screening": predictions[index - 1]} if SKIN_MODEL.is_file() else {}),
         **{sign: reviews.get(detection.box, {}).get(sign, "Not reviewed") for sign in VISIBLE_SIGNS}}
        for index, detection in enumerate(detections, 1)
    ]
    reviewed_count = sum(item.box in reviews for item in detections)
    st.progress(reviewed_count / len(detections), text=f"Observations saved for {reviewed_count} of {len(detections)} animals")
    st.dataframe(
        rows, hide_index=True, width="stretch",
        column_order=["Cattle", "Score (%)", *estimates[0], *VISIBLE_SIGNS, *(["Automatic skin screening"] if SKIN_MODEL.is_file() else []), "Left", "Top", "Right", "Bottom"],
    )
    csv_output = StringIO()
    writer = csv.DictWriter(csv_output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

    image_output = BytesIO()
    result.save(image_output, format="PNG")
    image_column, csv_column = st.columns(2)
    image_column.download_button(
        "Download annotated photo", image_output.getvalue(), "cattle.png", "image/png",
        icon=":material/download:", on_click="ignore", width="stretch",
    )
    csv_column.download_button(
        "Download screening CSV", csv_output.getvalue(), "cattle.csv", "text/csv",
        icon=":material/download:", on_click="ignore", width="stretch",
    )
