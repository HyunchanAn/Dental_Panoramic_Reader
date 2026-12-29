import io
import os
import sys
import gc
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from setup_env import ensure_weight_file
from api_server import decode_uploaded_radiograph_in_memory

st.set_page_config(page_title="Integrated AI Panoramic Reader", layout="wide")
st.title("Integrated AI Panoramic Radiograph Reader")
st.markdown("치아 우식 탐지와 치조골 소실 측정을 한 번에 제공하는 통합 분석 시스템입니다.")
st.info(
    "[비상업 연구용 고지 (Non-Commercial Research Only)] "
    "본 시스템 및 가중치는 학술 및 비상업적 연구 목적으로만 제공되며(CC BY-NC 4.0 / 공개 치과 방사선 데이터셋 기반), "
    "임상 진단이나 상업적 의료기기로 사용할 수 없습니다. 업로드된 영상 및 DICOM 파일은 디스크에 저장되지 않고 "
    "메모리(io.BytesIO) 내에서만 PHI 태그 익명화 후 처리됩니다."
)

st.sidebar.title("Configuration")

with st.sidebar.expander("Caries Detection Settings", expanded=True):
    model_source_c = st.radio("Caries 모델", ["기본 모델", "사용자 학습 모델"])
    custom_model_c = st.text_input("모델 경로 (.onnx)", "modules/Dental_002/models/best_refined.onnx")
    model_path_c = custom_model_c if model_source_c != "기본 모델" else "modules/Dental_002/models/best_refined.onnx"
    conf_threshold_c = st.slider("Confidence", 0.0, 1.0, 0.25)
    use_sahi_c = st.checkbox("Use SAHI", value=False)
    slice_size_c = st.select_slider("Slice Size", options=[320, 640, 800, 1024], value=640, disabled=not use_sahi_c)
    overlap_ratio_c = st.slider("Overlap Ratio", 0.0, 0.5, 0.2, 0.05, disabled=not use_sahi_c)
    use_clahe_c = st.checkbox("Apply CLAHE", value=True)
    clahe_clip_c = st.slider("CLAHE Clip", 0.0, 5.0, 2.0, 0.5, disabled=not use_clahe_c)
    show_xai_c = st.checkbox("Show XAI Heatmap", value=False)
    line_w_c = st.slider("Line Width", 1, 5, 2)

with st.sidebar.expander("Bone Loss Settings", expanded=True):
    pixels_per_mm = st.number_input("Pixels per mm (Calibration)", min_value=0.1, value=10.0, step=0.1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import torch

if os.path.join(BASE_DIR, "modules", "Dental_Core") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "modules", "Dental_Core"))
try:
    from dental_core import get_device
except ImportError:
    def get_device(prefer_gpu: bool = True) -> str:
        return "cuda" if (prefer_gpu and torch.cuda.is_available()) else "cpu"

try:
    from modules.registry import PredictorRegistry
    from modules.caries_predictor import CariesPredictorWrapper
    from modules.boneloss_predictor import BoneLossPredictorWrapper
    from modules.segmentation_predictor import SegmentationPredictorWrapper
    from modules.impacted_tooth_predictor import ImpactedToothPredictorWrapper
    from modules.missing_tooth_predictor import MissingToothPredictorWrapper
    from modules.age_predictor import AgePredictorWrapper
    from modules.osteoporosis_predictor import OsteoporosisPredictorWrapper
except ImportError as e:
    st.error(f"모듈 로드 에러: {e}")
    st.stop()


@st.cache_resource
def load_registry(model_path_c):
    registry = PredictorRegistry()

    def get_manifest_weight(weight_key: str) -> str:
        path = ensure_weight_file(weight_key)
        if not path:
            st.error(f"가중치({weight_key})를 로드할 수 없습니다. weights_manifest.yaml 및 네트워크 상태를 확인하십시오.")
            st.stop()
        return path

    c_path = model_path_c
    if not os.path.exists(c_path):
        c_path = get_manifest_weight("Dental_002_caries_detection")
    caries_wrapper = CariesPredictorWrapper(model_path=c_path)
    registry.register_module("Dental_002_caries_detection", caries_wrapper)

    boneloss_weight = get_manifest_weight("Dental_003_bone_loss_measurement")
    sam_weight = get_manifest_weight("Dental_003_sam")
    boneloss_wrapper = BoneLossPredictorWrapper(boneloss_weight, sam_weight, get_device())
    registry.register_module("Dental_003_bone_loss_measurement", boneloss_wrapper)

    seg_path = get_manifest_weight("Dental_008_segmentation_onnx")
    seg_wrapper = SegmentationPredictorWrapper(model_path=seg_path)
    registry.register_module("Dental_008_segmentation", seg_wrapper)

    impacted_wrapper = ImpactedToothPredictorWrapper()
    registry.register_module("Dental_009_impacted_tooth", impacted_wrapper)

    missing_wrapper = MissingToothPredictorWrapper()
    registry.register_module("Dental_010_missing_tooth", missing_wrapper)

    age_path = get_manifest_weight("Dental_011_age_estimation")
    age_wrapper = AgePredictorWrapper(model_path=age_path)
    registry.register_module("Dental_011_age_estimation", age_wrapper)

    from modules.periapical_predictor import PeriapicalPredictorWrapper

    periapical_path = get_manifest_weight("Dental_012_periapical")
    periapical_wrapper = PeriapicalPredictorWrapper(model_path=periapical_path)
    registry.register_module("Dental_012_periapical", periapical_wrapper)

    from modules.restoration_predictor import RestorationPredictorWrapper

    restoration_path = get_manifest_weight("Dental_013_restoration")
    restoration_wrapper = RestorationPredictorWrapper(model_path=restoration_path)
    registry.register_module("Dental_013_restoration", restoration_wrapper)

    osteo_weight_path = get_manifest_weight("Dental_014_osteoporosis")
    osteo_wrapper = OsteoporosisPredictorWrapper(weight_path=osteo_weight_path)
    registry.register_module("Dental_014_osteoporosis", osteo_wrapper)

    return registry


registry = load_registry(model_path_c)

if "pixels_per_mm" in locals():
    registry._predictors["Dental_003_bone_loss_measurement"].update_pixels_per_mm(pixels_per_mm)

uploaded_file = st.file_uploader("이미지 업로드 (파노라마 / DICOM)", type=["jpg", "jpeg", "png", "dcm", "dicom"])

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    img_rgb, is_dicom_upload = decode_uploaded_radiograph_in_memory(
        raw_bytes,
        filename=uploaded_file.name,
        content_type=getattr(uploaded_file, "type", "") or "",
    )
    image = Image.fromarray(img_rgb)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    st.image(image, caption="원본 이미지 (인메모리 디코딩 완료)", use_container_width=True)
    tab1, tab2, tab3 = st.tabs(["우식 탐지 (Caries)", "치조골 소실 (Bone Loss)", "통합 리포트 (Integrated)"])

    with tab1:
        if st.button("우식 탐지 실행"):
            with st.spinner("Caries Detection 중..."):
                results = registry.run_pipeline(
                    img_bgr,
                    ["Dental_002_caries_detection"],
                    conf_c=conf_threshold_c,
                    use_clahe_c=use_clahe_c,
                    clahe_clip_c=clahe_clip_c,
                    use_sahi_c=use_sahi_c,
                    slice_size_c=slice_size_c,
                    overlap_ratio_c=overlap_ratio_c,
                )
                res = results.get("Dental_002_caries_detection", {})
                if res.get("status") == "error":
                    st.error(f"에러 발생: {res.get('error_message')}")
                else:
                    final_boxes = res.get("predictions", [])
                    proc_bgr = res.get("processed_image_bgr", img_bgr)
                    res_img = Image.fromarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(res_img, "RGBA")
                    colors = {0: (0, 0, 255), 1: (0, 255, 255), 2: (255, 165, 0), 3: (128, 0, 128)}
                    for item in final_boxes:
                        b, c, i, label = item["bbox"], item["confidence"], item["class_id"], item["label"]
                        col = colors.get(i, (0, 0, 0))
                        draw.rectangle(b, outline=col, width=line_w_c)
                        draw.text((b[0], b[1] - 15), f"{label} {c:.2f}", fill=col)
                    st.image(res_img, use_container_width=True)
                    if show_xai_c:
                        viz, _ = registry._predictors["Dental_002_caries_detection"].explain(img_bgr)
                        if viz is not None:
                            st.image(viz, caption="XAI Heatmap (In-Memory)")

    with tab2:
        if st.button("치조골 판독 실행"):
            with st.spinner("Bone Loss 측정 중..."):
                results = registry.run_pipeline(img_rgb, ["Dental_003_bone_loss_measurement"])
                res = results.get("Dental_003_bone_loss_measurement", {})
                if res.get("status") == "error":
                    st.error(f"에러 발생: {res.get('error_message')}")
                else:
                    metrics = res.get("metrics", [])
                    landmarks = res.get("landmarks", [])

                    table_data = []
                    overlay = img_rgb.copy()

                    for lm_data in landmarks:
                        b = lm_data["bbox"]
                        cx, cy, w, h = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                        cv2.rectangle(overlay, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (0, 255, 0), 2)

                        for pt, c in [
                            (lm_data["mesial_cej"], (255, 0, 0)),
                            (lm_data["distal_cej"], (255, 0, 0)),
                            (lm_data["mesial_crest"], (0, 255, 255)),
                            (lm_data["distal_crest"], (0, 255, 255)),
                            (lm_data["root_apex"], (0, 0, 255)),
                        ]:
                            cv2.circle(overlay, (int(pt[0]), int(pt[1])), 5, c, -1)

                    for m in metrics:
                        table_data.append({"Tooth": m["tooth_number"], "RBL %": m["rbl_percent"], "Loss (mm)": m["loss_mm"]})

                    st.image(overlay, caption="Bone Loss Results")
                    st.dataframe(pd.DataFrame(table_data))

    with tab3:
        if st.button("통합 분석 실행 (Run All)"):
            st.info("전체 AI 모듈을 실행하여 다차원 진단 리포트를 생성합니다.")
            with st.spinner("통합 분석 중... (VRAM 최적화 적용)"):
                gc.collect()

                all_modules = registry.get_available_modules()
                results = registry.run_pipeline(
                    img_bgr,
                    all_modules,
                    conf_c=conf_threshold_c,
                    use_clahe_c=use_clahe_c,
                    clahe_clip_c=clahe_clip_c,
                    use_sahi_c=use_sahi_c,
                    slice_size_c=slice_size_c,
                    overlap_ratio_c=overlap_ratio_c,
                )

                gc.collect()

                st.subheader("통합 진단 리포트")

                overlay = img_rgb.copy()

                res_c = results.get("Dental_002_caries_detection", {})
                if res_c.get("status") == "success":
                    proc_bgr = res_c.get("processed_image_bgr", img_bgr)
                    overlay = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
                    colors = {0: (0, 0, 255), 1: (0, 255, 255), 2: (255, 165, 0), 3: (128, 0, 128)}
                    for item in res_c.get("predictions", []):
                        b, c, i, label = item["bbox"], item["confidence"], item["class_id"], item["label"]
                        col = colors.get(i, (0, 0, 0))
                        cv2.rectangle(overlay, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, line_w_c)
                        cv2.putText(
                            overlay,
                            f"{label} {c:.2f}",
                            (int(b[0]), int(b[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            col,
                            1,
                        )

                res_b = results.get("Dental_003_bone_loss_measurement", {})
                if res_b.get("status") == "success":
                    upper_cej_pts, lower_cej_pts, upper_crest_pts, lower_crest_pts = [], [], [], []
                    mid_y = img_rgb.shape[0] // 2
                    for lm_data in res_b.get("landmarks", []):
                        b = lm_data["bbox"]
                        cy = (b[1] + b[3]) / 2
                        m_cej, d_cej = (int(lm_data["mesial_cej"][0]), int(lm_data["mesial_cej"][1])), (
                            int(lm_data["distal_cej"][0]),
                            int(lm_data["distal_cej"][1]),
                        )
                        m_crest, d_crest = (int(lm_data["mesial_crest"][0]), int(lm_data["mesial_crest"][1])), (
                            int(lm_data["distal_crest"][0]),
                            int(lm_data["distal_crest"][1]),
                        )
                        tooth_num = lm_data.get("tooth_number", 0)

                        if 11 <= tooth_num <= 28 or (tooth_num == 0 and cy < mid_y):
                            upper_cej_pts.extend([m_cej, d_cej])
                            upper_crest_pts.extend([m_crest, d_crest])
                        else:
                            lower_cej_pts.extend([m_cej, d_cej])
                            lower_crest_pts.extend([m_crest, d_crest])

                    upper_cej_pts.sort(key=lambda p: p[0])
                    lower_cej_pts.sort(key=lambda p: p[0])
                    upper_crest_pts.sort(key=lambda p: p[0])
                    lower_crest_pts.sort(key=lambda p: p[0])

                    def draw_connected_line(pts, color):
                        for i in range(len(pts) - 1):
                            cv2.line(overlay, pts[i], pts[i + 1], color, 2)

                    draw_connected_line(upper_cej_pts, (255, 0, 0))
                    draw_connected_line(lower_cej_pts, (255, 0, 0))
                    draw_connected_line(upper_crest_pts, (255, 165, 0))
                    draw_connected_line(lower_crest_pts, (255, 165, 0))

                st.image(overlay, caption="통합 시각화 (002 우식 탐지 + 003 치조골 레벨)")

                st.markdown("### 기타 모듈 분석 결과")
                cols = st.columns(3)
                col_idx = 0
                for mod_name, res in results.items():
                    if mod_name in ["Dental_002_caries_detection", "Dental_003_bone_loss_measurement"]:
                        continue

                    with cols[col_idx % 3]:
                        st.markdown(f"[{mod_name}]")
                        if res.get("status") == "error":
                            st.error(res.get("error_message"))
                        else:
                            clean_res = {
                                k: v
                                for k, v in res.items()
                                if k != "status" and not isinstance(v, np.ndarray)
                            }
                            st.json(clean_res)
                    col_idx += 1

                st.success("모든 모듈 통합 분석이 완료되었습니다.")
