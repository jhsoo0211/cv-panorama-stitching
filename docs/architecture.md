# Architecture and Consolidation Notes

## Decision

두 CV 작업물을 비교한 뒤 `origin/main`의 메모리 안전 구현을 기준으로 삼고, 과제 버전에서 효과가 확인된 **24/28/35mm 후보군과 최대 내접 직사각형(LIR) 크롭 아이디어**만 선별해 통합했다.

| Concern | Retained choice | Reason |
|---|---|---|
| Memory | `origin/main`의 in-place weight/pyramid 처리와 10M-pixel guard | 큰 캔버스에서 다수의 full-size float 배열이 공존하지 않도록 제한 |
| Matching | SIFT + ratio test + cross-check, similarity 우선 fallback | 대응점 품질과 모델 복잡도의 균형 |
| Focal candidates | 24/28/35mm | 기존 50mm는 샘플에서 과대 캔버스·왜곡 위험이 컸고 유효 비교에 기여하지 못함 |
| Crop | morphology close + LIR + 보존율 guard | 검은 곡선 경계를 줄이되 과도한 세로·면적 손실 방지 |
| Blend | 메모리 안전한 6-band distance-weighted blend | 과제 버전의 Voronoi 구현은 full-canvas map/stack 메모리 비용이 큼 |
| Evidence | 실행 JSON, SHA-256, README 표, 생성형 DOCX | 하드코딩된 수치와 이미지 없는 보고서의 불일치 제거 |

과제 버전의 시각 결과와 보고서 형식은 참고했지만, Voronoi hard seam, 무제한 inlier 점수, 강제 LIR, 코드와 맞지 않는 Bilateral/Unsharp·LAB L-channel 주장은 채택하지 않았다.

## Runtime Pipeline

1. 숫자 순서로 `input_*.jpg`를 읽고 최대 입력 폭을 확인한다.
2. EXIF 초점거리가 없으면 24/28/35mm를 픽셀 초점거리로 환산한다.
3. 후보마다 원통 투영과 비네팅 보정을 수행한다.
4. CLAHE 이미지는 SIFT 검출에만 사용하고, 원본 색상 영상은 합성용으로 유지한다.
5. 인접 영상에서 ratio test와 cross-check를 통과한 매칭을 구한다.
6. RANSAC similarity를 우선하고 기준을 만족할 때만 affine/homography fallback을 선택한다.
7. 가운데 영상을 기준으로 변환을 체이닝하고 캔버스를 계산한다.
8. 캔버스가 10,000,000픽셀을 넘으면 blend 전에 해당 후보를 중단한다.
9. backward warp, LAB histogram matching, BGR 채널별 gain compensation, 6-band blending을 수행한다.
10. 검은 경계를 크롭하고 정량 점수로 최종 후보를 선택한다.

## Crop Guardrails

유효 마스크는 grayscale 값이 10보다 큰 픽셀로 만들고, 15×15 morphology close로 장면 내부의 작은 어두운 구멍을 메운다. 그 뒤 LIR을 계산한다.

LIR은 다음 조건을 모두 만족할 때만 사용한다.

- 너비와 높이가 각각 100픽셀 초과
- bounding rectangle 대비 면적 보존율 55% 이상
- bounding rectangle 대비 높이 보존율 60% 이상

조건을 만족하지 않으면 행별 유효 픽셀 비율 85%를 기준으로 상·하만 보수적으로 자른다. 이 fallback은 내용 손실을 줄이지만 35mm처럼 크게 휘어진 후보에는 검은 가장자리가 남을 수 있으며, 그 결과는 fill 점수로 감점된다.

## Candidate Score

최종 점수는 모든 구성 요소가 0~1 범위에 있도록 계산한다.

```text
score = 0.15 × saturated_inliers
      + 0.15 × fill_with_penalty
      + 0.15 × sharpness
      + 0.10 × geometric_consistency
      + 0.20 × crop_area_retention
      + 0.25 × crop_width_retention
```

`saturated_inliers = total / (total + pair_count × 1000)`이다. 이전 구현의 `total / (pair_count × 100)`은 1을 크게 초과해 “25% 가중치”가 실제로 점수 대부분을 차지했고, 기하 일관성이 0인 35mm를 잘못 선택했다.

보존율은 crop 전 composite 크기를 기준으로 한다. 이 변경으로 24mm의 높은 기하 점수만 보지 않고, 28mm가 더 넓은 장면과 높은 fill을 유지한다는 사실도 선택에 반영한다.

## Verified Sample

- 입력: 실제 도시 광장 JPEG 5장, 각 1280×960
- 실행일: 2026-08-23 (Asia/Seoul)
- Python/OpenCV 검증 환경: Python managed by `uv`, OpenCV 5.0.0, NumPy 2.4.6
- 전체 실행 시간: 57.2초
- 자동 선택: 28mm, 2713×890, score 0.7765, fill 99.89%
- 회귀 테스트: 7/7 통과

정확한 후보별 값과 파일 해시는 [`evidence/plaza-results.json`](evidence/plaza-results.json)에 있다.

## Known Limits

- RANSAC과 휴리스틱 가중치는 단일 샘플군에 맞춰 검증됐으며 일반적인 perceptual metric은 아니다.
- Homography fallback은 inlier를 늘리지만 원통 투영 가정에서 기하 왜곡을 키울 수 있다.
- distance-weighted multiband blend는 노출 차이를 완화하지만 움직이는 물체의 ghosting을 보장해 제거하지 않는다.
- 대규모 입력, 실시간 성능, 다양한 카메라 모델은 아직 benchmark하지 않았다.
