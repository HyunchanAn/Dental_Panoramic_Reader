# [ 261124 1624 랩탑 개발팀 ] (Dental_Panoramic_Reader#15 비공개 Hugging Face Space 토큰 준비 및 배포 런북)

## 1. 개요 및 선행 완료 상태

- 관련 이슈: [Dental_Panoramic_Reader#15](https://github.com/HyunchanAn/Dental_Panoramic_Reader/issues/15) (상위 총괄: [Dental_000#13](https://github.com/HyunchanAn/Dental_000/issues/13))
- 코드 및 컨테이너 선행 완료 항목 (커밋 `7d944c1`, 원격 CI 및 Docker 빌드 검증 완료):
  - CPU 전용 의존성 분리 (`requirements-cpu.txt`) 및 `requirements.txt` 정비
  - 서브모듈 자동 초기화 및 폴백 클론을 포함한 `Dockerfile`
  - 컨테이너 시작 시 `weights_manifest.yaml` 기반 가중치 자동 다운로드 엔트리포인트 (`docker_entrypoint.sh`)
  - 비공개 Hugging Face Space 배포 워크플로우 (`.github/workflows/deploy-hf-space.yml`)
  - Fail-Closed API 토큰 인증 (`DPR_API_TOKEN`) 및 인메모리 DICOM PHI 익명화

---

## 2. Hugging Face Write Token 발급 및 로컬 보안 주입 절차

1. [신규 Write 토큰 발급]:
   - https://huggingface.co/settings/tokens 에 접속한다.
   - 기존에 다른 프로젝트에서 사용 중인 토큰은 원문 재조회가 불가하며 `Refresh` 시 기존 연동이 해제되므로 건드리지 않고, 우측 상단 `[+ Create new token]`에서 `Write` 권한으로 전용 신규 토큰(예: `Dental_Panoramic_Reader_Space`)을 발급한다.
2. [로컬 안전 저장 (로그 노출 방지)]:
   - 토큰 원문은 버전 관리 파일이나 기록 로그에 남기지 않고, 로컬 전용(`127.0.0.1`) 일회성 입력 폼 또는 PowerShell `Read-Host -AsSecureString` 명령을 통해 로컬 사용자 환경 파일(`~/.env`의 `HF_TOKEN`) 및 Hugging Face 로컬 인증 저장소에만 등록한다.

---

## 3. 토큰 등록 후 배포 마감 4단계 체크리스트 — `[CLOSED / NOT_PLANNED — 원격 배포 보류 확정]`

- [x] 1. [보류 확정] `huggingface_hub.HfApi` 비공개/공개 Docker Space 생성 시도 -> 무료 계정(`isPro: False`) `402 Payment Required` 확인 후 로컬 전용 운용 결정으로 미진행 확정
- [x] 2. [보류 확정] Space Secrets(`DPR_API_TOKEN`, `DPR_CORS_ORIGINS`) 등록 미진행
- [x] 3. [정리 완료] GitHub Repository Secrets(`HF_TOKEN`, `HF_SPACE_REPO`) 임시 등록 후 로컬 전용 결정에 따라 삭제 정리 완료 (`gh secret list` 0건)
- [x] 4. [종결 완료] `Dental_Panoramic_Reader#15` (`CLOSED / NOT_PLANNED`) 및 `Dental_000#13`/`#17` (`CLOSED`) 종결 완료 (추후 PRO 구독 또는 별도 Docker 호스트 확보 시 본 런북 재사용 가능)

---

# [ 261130 1745 랩탑 개발팀 ] (로컬 전용 운용 결정에 따른 원격 HF Space 배포 보류)

- Hugging Face `Write` 권한 토큰(`chemahc94`) 로컬 등록 후 `HfApi.create_repo(space_sdk="docker")` 확인 결과, 현재 무료 계정(`isPro: False`)에서는 비공개(`private=True`)와 공개(`private=False`) 모두 `402 Payment Required` (PRO 구독 필수)로 생성이 차단됨을 확인함.
- 오너(Hyunchan An) 의사결정에 따라 유료 PRO 구독이나 외부 상시 서버(MiniPC 포함) 배포 없이 로컬 전용(`127.0.0.1:8000` + `localhost:3000`)으로만 운용하기로 확정함.
- 임시 등록했던 `HyunchanAn/Dental_Panoramic_Reader` GitHub Repository Secrets(`HF_TOKEN`, `HF_SPACE_REPO`)는 삭제 정리 완료함.
- 추후 외부 웹 배포가 필요해질 경우 PRO 구독 또는 별도 Docker 호스트 확보 후 본 런북 3절 체크리스트를 재개하면 됨.
