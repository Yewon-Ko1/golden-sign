# Golden Sign 베이스라인 웹캠 테스트

이 도구는 `model_test/lstm_tuning.ipynb`에서 학습한 LSTM 모델을 웹캠 입력으로 빠르게 검증하기 위한 독립 실행형 Streamlit 테스트 앱입니다. 기존 `golden-sign/mentra-miniapp`와 `golden-sign/server` 코드는 건드리지 않습니다.

## 분석 결과

### `lstm_tuning.ipynb`

- 모델 저장 위치: `model_test/models/lstm_tuned_sign_model.keras`
- 설정 저장 위치: `model_test/models/lstm_tuned_config.json`
- 학습 후보 sequence length: `30`, `60`, `90`; 최종 모델은 `lstm_tuned_config.json`의 `seq_len`을 따라갑니다.
- 기본 실시간 window: `30`프레임. 모델이 다른 `seq_len`으로 저장된 경우 `inference_adapter.py`에서 shape mismatch를 화면과 로그에 표시합니다.
- feature field 순서: `pose_keypoints_2d`, `hand_left_keypoints_2d`, `hand_right_keypoints_2d`
- feature 길이: `75 + 63 + 63 = 201`
- 전처리: 위 3개 field를 `(point, 3)`으로 reshape 후 confidence가 0보다 큰 점 기준으로 x/y 평균 중심을 빼고, x/y 표준편차 중 큰 값으로 나눕니다. 별도 MinMaxScaler/StandardScaler 파일은 사용하지 않습니다.
- label/class: `['귀', '머리', '목', '다리', '통증']`
- 모델 출력: 마지막 layer가 `Dense(..., activation='softmax')`이므로 확률로 해석합니다. logits처럼 보이면 adapter에서 softmax를 적용합니다.

### 예시 JSON

- top-level keys: `version`, `people`, `camparam`
- 사람 객체 위치: `people` dict
- 2D keypoints:
  - `face_keypoints_2d`: 210개 = 70점 x `[x, y, confidence]`
  - `pose_keypoints_2d`: 75개 = BODY_25 25점 x `[x, y, confidence]`
  - `hand_left_keypoints_2d`: 63개 = 21점 x `[x, y, confidence]`
  - `hand_right_keypoints_2d`: 63개 = 21점 x `[x, y, confidence]`
- 3D keypoints:
  - `face_keypoints_3d`: 280개 = 70점 x `[x, y, z, confidence]`
  - `pose_keypoints_3d`: 100개 = 25점 x `[x, y, z, confidence]`
  - `hand_left_keypoints_3d`: 84개 = 21점 x `[x, y, z, confidence]`
  - `hand_right_keypoints_3d`: 84개 = 21점 x `[x, y, z, confidence]`

MediaPipe Holistic은 공식 문서 기준 pose 33개, face 468개, 양손 각 21개 landmark를 반환합니다. OpenPose 계열 JSON은 BODY_25 25점, face 70점, hand 21점을 사용하므로 변환 테이블을 둡니다. FaceMesh 468 -> OpenPose face70은 눈/코/입 중심으로 근사했고, 얼굴 외곽선은 정확한 학습 데이터 OpenPose 결과와 차이가 날 수 있습니다.

이 앱은 legacy `mp.solutions.holistic` API를 사용합니다. Python 3.14용 `mediapipe 0.10.35`처럼 `tasks`만 있는 배포판에서는 `AttributeError: module 'mediapipe' has no attribute 'solutions'`가 발생할 수 있으므로 Python 3.12 venv를 사용하세요.

### Upper-body-only MediaPipe pose mode

웹 연동 테스트에서는 MediaPipe Pose가 화면에 보이지 않는 하체를 추정해 반환하는 문제를 줄이기 위해 OpenPose BODY_25 기준 무릎, 발목, 발끝, 발뒤꿈치 keypoint를 confidence 0으로 비활성화합니다.

비활성화되는 BODY_25 index는 10, 11, 13, 14, 19, 20, 21, 22, 23, 24입니다.

JSON 배열 길이와 모델 입력 차원은 그대로 유지합니다. 따라서 LSTM 모델 입력은 기존과 동일하게 30프레임 x 201차원입니다.

참고:

- MediaPipe Holistic 문서: https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/holistic.md
- OpenPose output/keypoint 개요: https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/02_output.md

## 설치

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign/test/model_test
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r web_baseline_test/requirements.txt
```

실제 Keras 모델 추론과 MediaPipe legacy Holistic을 함께 쓰려면 TensorFlow와 `mp.solutions.holistic` wheel이 제공되는 Python을 사용하세요. 이 프로젝트에서는 Python 3.12를 권장합니다.

## 실행

`web_baseline_test`는 현재 파일 위치를 기준으로 `test/model_test` 루트를 자동 계산합니다. 앱을 `golden-sign` 루트에서 실행해도, `test/model_test/web_baseline_test` 안에서 실행해도 모델 경로와 기준 JSON 경로를 찾도록 처리되어 있습니다.

권장 실행:

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign
test/model_test/.venv312/bin/python -m streamlit run test/model_test/web_baseline_test/app.py
```

또는:

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign/test/model_test/web_baseline_test
../.venv312/bin/python -m streamlit run app.py
```

브라우저에서 웹캠 권한을 허용하면 카메라 화면, 변환된 JSON 기반 skeleton overlay, 예측 결과와 디버그 정보가 표시됩니다.

기준 JSON이 없으면 schema 비교만 건너뛰고 앱은 계속 실행됩니다. 실시간 MediaPipe 변환, 30프레임 버퍼, 모델 추론 흐름은 유지됩니다.

## 필요한 파일

- `lstm_tuning.ipynb`
- `NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json`
- 모델 파일: `models/lstm_tuned_sign_model.keras`
- 모델 설정: `models/lstm_tuned_config.json`

모델 파일을 찾을 수 없으면 추론은 실행하지 않고, 화면에 다음 의미의 오류를 표시합니다.

```text
Model file not found. Run lstm_tuning.ipynb and save the model, or update config.py.
```

이 상태에서도 웹캠 추출, OpenPose-style JSON 변환, skeleton overlay, JSON 저장은 확인할 수 있습니다.

## 화면 기능

- 카메라 + converted JSON skeleton overlay
- 인식 결과, 모델 신뢰도, Top-3
- 왼손/오른손 인식 여부
- segment state: `IDLE`, `SIGNING`, `INFERING`, `ENDED`
- buffer 상태: 기본 `0/30`
- FPS, inference time
- hands missing count, segment length, motion energy
- 최근 저장 JSON 경로
- 정답 라벨 선택 시 누적 테스트 정확도

화면에 표시되는 값은 정답이 없는 실시간 상황에서는 "정확도"가 아니라 "모델 신뢰도"입니다. 정답 라벨을 선택한 경우에만 누적 테스트 정확도를 계산합니다.

top1 confidence가 `0.7` 이하이면 인식 결과 영역에는 `추론 중`이 표시됩니다. Top-3와 raw prediction 디버그 정보는 계속 확인할 수 있습니다.

## 저장 위치

실행마다 session 폴더가 생성됩니다.

```text
web_baseline_test/outputs/
├── keypoints_json/<YYYYmmdd_HHMMSS_session>/frame_000001_keypoints.json
├── windows/<YYYYmmdd_HHMMSS_session>/window_000001.npy
├── windows/<YYYYmmdd_HHMMSS_session>/window_000001_meta.json
└── logs/<YYYYmmdd_HHMMSS_session>.jsonl
```

실제 output 파일은 `outputs/.gitignore`로 제외하고 `.gitkeep`만 남깁니다.

## 도구

예시 JSON 구조 확인:

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign/test/model_test
python -m web_baseline_test.tools.inspect_json \
  NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json
```

생성 JSON과 예시 JSON schema 비교:

```bash
python -m web_baseline_test.tools.compare_schema \
  --example ./NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json \
  --generated ./web_baseline_test/outputs/keypoints_json/<session>/frame_000001_keypoints.json
```

저장된 JSON 디렉터리에서 offline inference:

```bash
python -m web_baseline_test.tools.offline_infer_from_json_dir \
  --json-dir ./web_baseline_test/outputs/keypoints_json/<session>
```

## 낮은 인식률 점검

- MediaPipe 좌표를 pixel 좌표로 변환했는지 확인합니다.
- `mirror_display`와 `mirror_processing`을 혼동해 모델 입력 좌표를 반전시키지 않았는지 확인합니다.
- OpenPose BODY_25 순서와 MediaPipe pose 순서가 섞이지 않았는지 확인합니다.
- FaceMesh 468 -> face70 근사 매핑의 domain gap을 고려합니다.
- notebook의 feature 순서와 현재 feature 순서가 같은지 확인합니다.
- 모델 저장 config의 `seq_len`과 실시간 `window_size`가 맞는지 확인합니다.
- 웹캠 FPS와 motion blur 때문에 손 landmark가 끊기지 않는지 확인합니다.
- 학습 데이터는 AI Hub/OpenPose 좌표이고 실시간 입력은 MediaPipe 기반이므로 domain gap이 생길 수 있습니다.
