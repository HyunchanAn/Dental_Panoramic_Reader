![Status](https://img.shields.io/badge/Status-v1.1%20Release-brightgreen "Status") ![Python](https://img.shields.io/badge/Python-3.11%2B-blue "Python") ![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2F%20YOLOv8%20%2F%20ONNX-red "Backend") ![UI](https://img.shields.io/badge/UI-Streamlit%20%2F%20React%20Gateway-orange "UI") ![License](https://img.shields.io/badge/License-MIT-green "License") ![CI/CD Pipeline](https://img.shields.io/badge/CI%2FCD%20Pipeline-passing-brightgreen?logo=github "CI/CD Pipeline")

# Dental_Panoramic_Reader: Integrated Panoramic AI Diagnostic Gateway & Orchestrator (파노라마 통합 진단 파이프라인 및 게이트웨이)

> [!WARNING]
> Research-Only Software: Not for clinical diagnosis, patient management, or commercial medical use. Not FDA or MFDS cleared. Source code is MIT-licensed; third-party datasets, sample radiographs, and derived model weights remain subject to their upstream non-commercial research licenses (e.g., CC BY-NC-SA 4.0).

## Screenshots / 화면 예시

![Streamlit workbench integrated report](docs/images/streamlit_workbench_integrated_result.png)

*Streamlit workbench (`app.py`): integrated report with caries boxes (Dental_002) and alveolar bone level lines (Dental_003), plus per-module results. / Streamlit 워크벤치(`app.py`) 통합 진단 리포트: 우식 탐지 박스(Dental_002)와 치조골 레벨 선(Dental_003), 모듈별 분석 결과.*

![Dental_015 panorama analysis view](docs/images/dental_015_analysis_overlays_fdi_list.png)

*Dental_015 web UI: panorama analysis view with multi-module overlays, the FDI tooth list with manual correction, and the diagnostic summary. / Dental_015 웹 UI 파노라마 분석 화면: 다중 모듈 오버레이, FDI 치아 식별 목록 및 수동 보정, 진단 요약.*

![Dental_015 longitudinal comparison demo](docs/images/dental_015_longitudinal_compare_demo.png)

*Dental_015 web UI: T1 vs T2 longitudinal comparison view, showing built-in demo data (not an inference result). / Dental_015 웹 UI T1 vs T2 시계열 종단 비교 화면(내장 데모 데이터이며 추론 결과가 아님).*

> All screenshots are research demo screens captured on CPU using the bundled DENTEX public sample (`sample_panorama.png`, CC BY-NC-SA 4.0). They are not clinical readings. / 모든 화면은 동봉된 DENTEX 공개 샘플(`sample_panorama.png`, CC BY-NC-SA 4.0)을 CPU에서 실행해 캡처한 연구용 데모 화면이며, 임상 판독 결과가 아닙니다.

## Quickstart (English)

`Dental_Panoramic_Reader` is an end-to-end multi-module panoramic radiograph analysis orchestrator and FastAPI/Streamlit gateway connecting 9 diagnostic AI modules (`Dental_002`, `003`, `008`, `009`, `010`, `011`, `012`, `013`, `014`) plus optional super-resolution (`Dental_004`).

1. Clone and install (local Python):
   ```bash
   git clone --recursive https://github.com/HyunchanAn/Dental_Panoramic_Reader.git
   cd Dental_Panoramic_Reader
   pip install -r requirements.txt
   python setup_env.py
   ```
2. Run FastAPI gateway (Fail-Closed authentication requires `DPR_API_TOKEN`):
   ```bash
   # Linux/macOS
   export DPR_API_TOKEN="your-local-dev-token"
   uvicorn api_server:app --host 127.0.0.1 --port 8000

   # Windows PowerShell
   $env:DPR_API_TOKEN="your-local-dev-token"
   uvicorn api_server:app --host 127.0.0.1 --port 8000
   ```
   Test with the bundled DENTEX public sample (`sample_panorama.png`):
   ```bash
   curl -H "X-API-Token: your-local-dev-token" \
     -F "file=@sample_panorama.png" \
     http://127.0.0.1:8000/api/v1/infer
   ```
3. Run with Docker (default `SERVER_MODE=api` on port `7860`; mount local weights and set `SKIP_WEIGHT_DOWNLOAD=1` to avoid re-downloading on restart):
   ```bash
   docker build -t dental-panoramic-reader .

   # FastAPI mode (default)
   docker run --rm -p 7860:7860 \
     -e SERVER_MODE=api \
     -e DPR_API_TOKEN="your-local-dev-token" \
     -e SKIP_WEIGHT_DOWNLOAD=1 \
     -v "$(pwd)/modules:/app/modules" \
     dental-panoramic-reader

   # Streamlit mode (local workbench; no built-in auth, bind to 127.0.0.1 only)
   docker run --rm -p 127.0.0.1:7860:7860 \
     -e SERVER_MODE=streamlit \
     -e SKIP_WEIGHT_DOWNLOAD=1 \
     -v "$(pwd)/modules:/app/modules" \
     dental-panoramic-reader
   ```
4. Connect the dedicated React web UI ([HyunchanAn/Dental_015](https://github.com/HyunchanAn/Dental_015)):
   - Start `Dental_Panoramic_Reader` on `http://127.0.0.1:8000` with `DPR_API_TOKEN` set.
   - Start `Dental_015` (`npm install && npm run dev` on `http://localhost:3000`) and enter the same `DPR_API_TOKEN` in the developer settings tab. `Dental_015` also supports offline demo modes (`Load Demo` and T1 vs T2 longitudinal comparison demo) without running the backend.

---

## 개요

`Dental_Panoramic_Reader`는 파노라마 방사선 사진(Panoramic Radiograph)을 입력받아 화질 개선부터 치아 인스턴스 분할·FDI 치식 식별, 우식 탐지, 치근단 병소 탐지, 치조골 소실량 계측, 매복 사랑니 난이도 분석, 결손치 파악, 치아 연령 추정, 수복물 분류, 골다공증 위험도 스크리닝까지 아우르는 End-to-End 통합 진단 오케스트레이터 및 FastAPI 게이트웨이입니다.

- [학습 및 추론 하드웨어 사양]:
  - Development / Inference Env (랩탑 워크스테이션): Intel Core i5-14450HX, NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM), 16GB RAM
  - Training Env (메인 워크스테이션): AMD Ryzen 9 9900X, NVIDIA GeForce RTX 5080 (16GB VRAM), 64GB RAM
- [E2E 추론 벤치마크 및 메모리 관리]:
  - Inference Latency: 파노라마 1장당 약 `2.5 seconds` (E2E 전체 파이프라인)
  - VRAM Peak: `core/model_manager.py`의 동적 모델 로드·언로드(Dynamic Load & Unload) 기법으로 9개 진단 모듈(선택적 `Dental_004` 포함 10개) 구동 시 최대 `~6.5GB VRAM` 이하 유지

---

## 주요 기능 및 아키텍처

### 1. 핵심 파이프라인 데이터 흐름 (Architecture & Data Flow)

파이프라인은 Python 런타임 내장 참조(In-memory Submodule Call)와 FastAPI 게이트웨이(`api_server.py`)를 통해 최적화된 속도로 동작하며, `Dental_015` 임상 웹 대시보드에 SSOT JSON 리포트(SHA-256 해시 및 전처리 ID 바인딩 포함)를 제공합니다.

```mermaid
graph TD
    Input["Raw Panoramic Image"] --> |Optional| SR("Dental_004: Super Resolution<br/>이미지 화질 개선")
    Input --> |Bypass| MainFlow
    SR --> MainFlow{"Image Ready"}

    MainFlow --> D8_Class("Dental_008_Classifier: Deciduous Check<br/>유치 식별 및 성인 치열 가드")
    MainFlow --> D14("Dental_014: Osteoporosis Screening<br/>골다공증 위험도 스크리닝")
    D8_Class --> |"Tooth Segmentation"| D8_Seg("Dental_008: Tooth Segmentation<br/>치아 분할 및 FDI 부여")

    D8_Seg --> |"Tooth ROI"| D2("Dental_002: Caries Detection<br/>2-Stage 512px 패치 우식 탐지")
    D8_Seg --> |"Tooth ROI"| D12("Dental_012: Periapical Lesion<br/>치근단 병소 및 다근 Apex 매핑")
    D8_Seg --> |"Tooth ROI"| D13("Dental_013: Restoration Predictor<br/>31-Class YOLOv8-seg 수복물 분류")
    D8_Seg --> |"Tooth Contours"| D9("Dental_009: Impacted Tooth<br/>매복 제3대구치 난이도 분석")
    D8_Seg --> |"FDI & BBoxes"| D10("Dental_010: Missing/Supernumerary<br/>동적 정중선 기반 결손/과잉치 분석")
    D8_Seg --> |"FDI Data"| D11("Dental_011: Age Prediction<br/>ResNet-50 치아 연령 추정")
    D8_Seg --> |"Skip if Child"| D3("Dental_003: Bone Loss<br/>SAM + 방사선 밀도 치조골 소실 계측")

    D2 --> OutputReport(("Final SSOT Report<br/>JSON & UI Render"))
    D3 --> OutputReport
    D9 --> OutputReport
    D10 --> OutputReport
    D11 --> OutputReport
    D12 --> OutputReport
    D13 --> OutputReport
    D14 --> OutputReport

    subgraph "GPU Memory Orchestration"
        MM["Model Manager<br/>(OOM 방지 / 동적 Load & Unload)"]
    end

    classDef optional fill:#f9f,stroke:#333,stroke-width:2px,stroke-dasharray: 5 5,color:#000;
    classDef core fill:#bbf,stroke:#333,stroke-width:2px,color:#000;
    classDef analysis fill:#bfb,stroke:#333,stroke-width:2px,color:#000;
    classDef output fill:#fbb,stroke:#333,stroke-width:2px,color:#000;

    class SR optional;
    class D8_Class,D8_Seg core;
    class D2,D3,D9,D10,D11,D12,D13,D14 analysis;
    class OutputReport output;
```

### 2. 각 서브모듈(Submodule)별 상세 역할 (`9개 진단 모듈 + 선택적 Dental_004`)
1. [`ModelManager` (`core/model_manager.py`)]: `Dental_Core`의 `get_device()` 및 `get_onnx_providers()`와 연동하여 VRAM 초과를 방지하기 위해 각 서브모듈 가중치를 추론 시점에만 동적으로 GPU에 로드하고 완료 즉시 언로드합니다.
2. [`Dental_004` (Super Resolution — 선택적 전처리)]: 저선량·저화질 파노라마 입력 시 `SwinIR-Lightweight` 타일링 복원으로 대비·노이즈를 개선합니다.
3. [`Dental_008` (Tooth Segmentation & Deciduous Classification — 코어)]:
   - `Classifier`: 유치(Deciduous) 포함 여부를 판별하며(BGR->RGB 정규화 및 `pos_weight=10.4` 로짓 보정 + 영구치 24개 이상/사랑니 존재 시 성인 치열 확정 가드), 소아 혼합치열일 경우 성인 치조골 기준이 적용되는 `Dental_003` 실행을 자동으로 건너뜁니다.
   - `Segmentation`: `YOLOv8m-seg`로 개별 치아 바운딩 박스와 마스크를 추출하고 2-Stage DP 시퀀스 매처로 FDI 번호(`11`~`48`)를 부여합니다.
4. [`Dental_002` (Caries Detection)]: 개별 치아 패치(`512x512`)를 크롭하여 우식 병소를 탐지하고 원본 치아 BBox 경계 내(5% 안전 마진)로 역투영합니다.
5. [`Dental_003` (Alveolar Bone Loss Measurement)]: `Dental_008` 치아 컨투어 및 `SAM ViT-B` 마스크와 전체 치아 마스크(`all_teeth_mask`) 배제 치간부 `CLAHE` 방사선 밀도 프로파일(`radiographic_densitometric_cej_crest_v2`)을 결합하여 치아별 RBL(%)·흡수량(mm)·AAP/EFP 병기(Stage I~IV) 및 해부학적 골소실 4점 폴리곤을 산출합니다.
6. [`Dental_012` (Periapical Lesion Detection)]: `YOLO11s` 음성 배경 증강 모델로 치근단 병소를 탐지하고 상·하악 다근치 치근단(Apex) 앵커점 기준으로 원인 FDI 치아를 매핑합니다.
7. [`Dental_013` (Restoration & Prosthesis Classification)]: 31-Class `YOLOv8-seg` ONNX 모델(`best_restoration_model.onnx`)을 통해 수복물을 검출하고 4대 임상 범주(`Crown/Bridge`, `Implant`, `Inlay/Onlay`, `Endodontic (RCT)`) 및 FDI 치아 번호에 매핑합니다.
8. [`Dental_009` (Impacted Third Molar Analysis)]: 제3대구치와 인접 제2대구치 컨투어 PCA 장축 각도(Winter's Classification) 및 맹출 깊이(Pell & Gregory Level A/B/C)를 분석합니다.
9. [`Dental_010` (Missing & Supernumerary Tooth Detection)]: 최소 치아 수 가드(`< 8`), 동적 정중선 추정, 인접치 갭 비율 휴리스틱(`gap_ratio >= 1.55`)으로 결손치를 판별합니다.
10. [`Dental_011` (Dental Age Estimation)]: `ResNet-50` 하이브리드 회귀 모델(`best_hybrid_age_model.onnx`, `weights_manifest.yaml` 기준)로 치아 연령(`findings.ageEstimation`)을 추정합니다.
11. [`Dental_014` (Osteoporosis Screening)]: `OsteoMAENet`(`best.pt`)과 하악 피질골 형태학적 특징(`morphology_features`) 융합을 통해 골다공증 위험도(`C1/C2/C3`)를 스크리닝합니다.
12. [치주 위험도 평가 및 누락 데이터 경고 게이트 (`core/periodontal_risk_gate.py`)]: `POST /api/v1/infer`에서 선택적 임상 메타데이터(`clinical_metadata`: `psiScore`, `bopPercent`, `plaqueIndex`, `smokingStatus`, `diabetesStatus`, `hba1cPercent`, `ageYears`)를 지원합니다. 파노라마 단독 입력 등 필수 임상 지표가 누락된 경우 확정 위험도·등급 판정을 보류(`INCOMPLETE_CLINICAL_DATA`)하고 누락 항목을 명시적으로 경고하며, 치은연하 치석·탐침 깊이 등 방사선 불가 항목의 환각을 차단합니다.
13. [`Dental_015` HiTL 오답 교정 저장·조회 API]: `POST /api/v1/hitl/save` 및 `GET /api/v1/hitl/{document_id}`를 통해 `Dental_Core` `dental_core.panorama_hitl.v1` 스키마 검증 후 Golden JSON을 저장·조회합니다.

---

## 벤치마크 및 검증 성능

- 게이트웨이 헬스체크(`GET /api/v1/health`): 9개 진단 모듈(`008, 002, 012, 010, 003, 009, 013, 014, 011`)의 `configured`, `loaded`, `ready` 상태를 분리 검증하며 동적 상태(`HEALTHY` / `DEGRADED` / `UNHEALTHY`)를 반환합니다.
- 중앙 및 로컬 통합 테스트 스위트(`tests/test_api_and_pipeline.py`, `tests/test_longitudinal.py`, `Dental_000/tests/tests_panoramic_reader`): Fail-Closed 토큰 인증, 인메모리 DICOM PHI 스트리핑 및 PNG 프리뷰(`previewImageDataUrl`), 헬스체크 Readiness, `ANON-` 익명 `patientId` 및 `moduleExecutionStatus`, `Dental_011` 연동, 치주 잠정 예후 게이트, 파이프라인 초기화 및 저장소 위생 테스트 전원 통과(`13 passed`).

---

## 데이터셋 출처 및 라이선스

본 프로젝트의 각 서브모듈 학습 및 검증에 사용된 주요 데이터셋 출처는 다음과 같습니다(원본 제한 데이터셋은 저장소에 재배포하지 않습니다):
1. [DENTEX Challenge 2023 (`CC BY-NC-SA 4.0`)]: `Dental_008` (치아 분할 및 FDI), `Dental_002` (우식 패치 탐지), `sample_panorama.png`.
2. [Mendeley Periapical Lesions Dataset (`DOI: 10.17632/kx52tk2ddj.3`, `CC BY 4.0`)]: `Dental_012` (치근단 병소 탐지).
3. [Zenodo Panoramic Radiography Datasets (`4457648` & `16745408`, `CC BY 4.0`)]: `Dental_003` (치조골 소실) 및 `Dental_011` (치아 연령 추정).
4. [Kaggle Dental Disease Panoramic Detection (`lokisilvres`)]: `Dental_013` (수복물 분할).
5. [BRAR-anchored Multimodal Dataset (*Nature Scientific Data* / Figshare, `CC BY 4.0`)]: `Dental_014` (`OsteoMAENet` 골다공증 위험도 스크리닝 프로토타입; 원 데이터셋의 치조골 흡수 연령비 BRAR `level_1~3`을 `C1/C2/C3` 프록시 라벨로 활용, 기존 `Sharda Dataset`은 환자 식별자 손실 및 데이터 누수 문제로 배제됨).
6. [소스 코드 라이선스]: 본 저장소의 소스 코드는 `MIT License` ([LICENSE](LICENSE), `Copyright (c) 2026 Hyunchan An`) 하에 배포됩니다.

---

## 설치 및 실행 방법

### 1. 소스코드 클론 및 가중치 세팅
```bash
git clone --recursive https://github.com/HyunchanAn/Dental_Panoramic_Reader.git
cd Dental_Panoramic_Reader
pip install -r requirements.txt
python setup_env.py
```

### 2. 애플리케이션 실행 (로컬 FastAPI 게이트웨이, Docker 자산 및 테스트)
```bash
# FastAPI Gateway (로컬 전용 운용 기본 포트 API_PORT=8000; DPR_API_TOKEN 필수)
uvicorn api_server:app --host 127.0.0.1 --port 8000

# 선택적 Docker/CPU 배포 자산 (원격 HF Space 배포는 보류 종결, 추후 외부 호스팅 시 재사용)
pip install -r requirements-cpu.txt
# weights_manifest.yaml 기반 컨테이너 시작: docker_entrypoint.sh (PORT=7860)

# Streamlit 통합 워크벤치 (로컬 127.0.0.1 바인딩 래퍼 또는 전용 포트 8500)
python run.py

# 로컬 단위 테스트 실행
pytest tests -v

# 또는 Streamlit 직접 실행
streamlit run app.py --server.port 8500
```

### 3. 중앙집중식 통합 테스트 실행
```bash
pytest ../Dental_000/tests/tests_panoramic_reader -v
```

---

## 참고 문헌 및 연구용 실행 주의사항

- 전체 시리즈 라이선스 및 데이터셋 출처 매트릭스: `Dental_000/reports_archive/261020_0205_Dental_Series_License_and_Data_Provenance_Matrix.md`
- 전용 웹 UI 저장소: [HyunchanAn/Dental_015](https://github.com/HyunchanAn/Dental_015) (`http://localhost:3000` <-> `http://127.0.0.1:8000`)
- [라이선스 및 사용 범위 구분]:
  - 소스 코드: `MIT License` ([LICENSE](LICENSE)) 하에 공개 및 재사용 가능
  - 데이터셋, 공개 샘플(`sample_panorama.png`) 및 파생 모델 가중치: `CC BY-NC-SA 4.0` 등 원 데이터셋 라이선스 승계 (비영리 연구 전용, 상용 배포 금지)
  - 임상 및 의료기기 면책: 연구 전용 프로토타입이며 임상 진단/치료 결정에 사용할 수 없음 (FDA/MFDS 미승인)
- [보안 및 실행 주의사항]:
  - 기본 실행 주소: `127.0.0.1` (로컬 전용), `api_server.py`는 `DPR_API_TOKEN` Fail-Closed 인증 필수
  - `app.py`(Streamlit)는 기본 무인증이므로 외부 노출 시 사전 탑재 공개 샘플 선택형으로 제한하고 실제 환자 영상 업로드를 차단할 것
  - 오픈 데이터셋 외 민감 의료데이터(PHI 포함 실환자 영상)의 외부 업로드 금지
  - API 키/토큰은 환경변수로만 관리하며, 외부 접근이 필요하면 `ALLOW_EXTERNAL_ACCESS=true`로만 명시적 허용
