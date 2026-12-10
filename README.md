# Memory-Bounded Panorama Stitching

<p align="center">
  <img src="docs/assets/intro.svg" alt="Memory-Bounded Panorama Stitching 소개 애니메이션" width="100%">
</p>

**원통 투영, SIFT/RANSAC 정합, 6-band 멀티밴드 블렌딩을 연결한 재현 가능한 OpenCV 파노라마 파이프라인**

좌→우로 촬영한 5장의 1280×960 이미지를 하나의 파노라마로 합성합니다. 비정상적으로 큰 캔버스를 합성 전에 거부하는 **1,000만 픽셀 메모리 예산**, 내용 보존형 크롭, 0~1 범위의 품질 점수와 회귀 테스트를 함께 제공합니다.

## Result

![28mm best panorama](docs/assets/plaza-panorama.jpg)

실제 샘플을 2026-08-23에 재실행한 결과, **28mm 후보가 2,713×890 파노라마로 최종 선택**되었습니다. 24mm는 기하 일관성이 높지만 가로 장면을 많이 잘랐고, 35mm는 넓게 보존되는 대신 왜곡과 검은 경계가 커졌습니다.

| Focal | Output | Score | Inliers | Fill | Area retained | Width retained |
|---:|---:|---:|---:|---:|---:|---:|
| 24mm | 1,842×845 | 0.7644 | 8,844 | 99.82% | 52.39% | 69.56% |
| **28mm** | **2,713×890** | **0.7765** | **8,208** | **99.89%** | **59.46%** | **86.46%** |
| 35mm | 4,044×1,013 | 0.7282 | 9,137 | 96.81% | 48.96% | 92.99% |

원시 측정값과 파일 해시는 [`docs/evidence/plaza-results.json`](docs/evidence/plaza-results.json), 구현 판단과 비교 근거는 [`docs/architecture.md`](docs/architecture.md)에 기록했습니다.

## Pipeline

```mermaid
flowchart LR
    A["input_*.jpg"] --> B["Cylindrical warp"]
    B --> C["SIFT + ratio test + cross-check"]
    C --> D["RANSAC transform"]
    D --> E["Transform chaining"]
    E --> F["10M-pixel guard"]
    F --> G["6-band blending"]
    G --> H["Retention-aware crop"]
    H --> I["Bounded quality score"]
    I --> J["result_panorama.jpg"]
```

## Engineering Decisions

- **Memory guardrail** — 계산된 캔버스가 `MAX_CANVAS_PIXELS = 10_000_000`을 넘으면 대형 float pyramid를 만들기 전에 후보를 건너뜁니다.
- **In-place pyramid reuse** — 가중치 정규화와 Laplacian pyramid 버퍼를 재사용해 피크 메모리를 줄입니다.
- **Robust matching** — Lowe ratio test와 cross-check 뒤 similarity를 우선하고, 근거가 충분할 때만 affine/homography fallback을 사용합니다.
- **Retention-aware crop** — morphology close 뒤 최대 내접 직사각형을 찾되, 면적 55%·높이 60% 보존 조건을 통과할 때만 적용합니다.
- **Bounded selection score** — inlier 수를 포화 정규화하고 fill, sharpness, geometry, crop 후 면적·가로 보존율을 모두 0~1 범위로 평가합니다.
- **Conservative enhancement** — CLAHE는 SIFT 검출용으로만 사용하며 Bilateral, Unsharp, saturation boost는 기본값에서 꺼져 있습니다.

## Run

```bash
python -m pip install -r requirements.txt
python panorama_stitcher.py
```

스크립트는 같은 폴더의 `input_1.jpg`, `input_2.jpg`, ... 파일을 숫자 순서로 읽습니다. EXIF 초점거리가 없으면 24/28/35mm를 평가하고 후보별 JPEG, 최종 `result_panorama.jpg`, `results.json`을 생성합니다. 생성물은 Git에서 제외하고, 검증된 스냅샷만 `docs/` 아래에 보관합니다.

기술 보고서를 다시 만들려면 다음을 실행합니다.

```bash
python -m pip install -r requirements-docs.txt
python tools/build_report.py
```

## Tests

```bash
python -m unittest -v test_panorama_memory.py
```

현재 7개 회귀 테스트가 메모리 버퍼 재사용, pyramid 복원, 캔버스 예산, 크롭 보존 조건, 점수 범위와 기하·보존율 반영을 확인합니다. GitHub Actions도 같은 테스트를 실행합니다.

## Scope and Limitations

- 입력은 겹침이 충분한 좌→우 촬영 순서를 전제로 합니다.
- 움직이는 피사체, 노출 차이, 시차와 수직 틸트가 큰 장면에서는 ghosting이나 국소 어긋남이 생길 수 있습니다.
- 최종 28mm 샘플의 fill은 99.89%이며, 가장자리의 미세한 어두운 픽셀까지 완전히 제거됐다고 주장하지 않습니다.
- 점수 가중치는 이 샘플에서 시각 품질과 장면 보존의 균형을 맞춘 휴리스틱이며, 대규모 데이터셋으로 학습·검증된 지표가 아닙니다.

## Repository Map

| Path | Purpose |
|---|---|
| `panorama_stitcher.py` | 전체 스티칭·평가 파이프라인 |
| `test_panorama_memory.py` | 메모리·크롭·평가 회귀 테스트 7개 |
| `input_*.jpg` | 재현용 1280×960 입력 5장 |
| `docs/architecture.md` | 구현 비교, 선택 근거, 점수 정의 |
| `docs/evidence/plaza-results.json` | 실행 수치와 SHA-256 증거 |
| `docs/panorama-stitching-report.docx` | 이미지가 포함된 제출·포트폴리오 보고서 |
| `tools/build_report.py` | 결과 JSON과 이미지로 보고서 재생성 |
