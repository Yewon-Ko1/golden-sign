# Golden Sign 5초 단일 동작 테스트

실시간 sliding window를 사용하지 않고, 5초 동안 하나의 동작을 촬영한 뒤 한 번만 추론하는 테스트입니다. 촬영된 프레임의 MediaPipe keypoint는 OpenPose/AI Hub 호환 JSON으로 변환해 저장할 수 있습니다.

## web_baseline_test와 차이

`web_baseline_test`: 실시간 연속 추론 테스트

`five_second_capture_test`: 5초 단일 동작 촬영 후 1회 추론 테스트

이 앱은 기존 `web_baseline_test`와 `json-test`를 수정하지 않고 독립 폴더에서 동작합니다.

## 실행 방법

golden-sign 루트에서 실행:

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign
./test/model_test/.venv312/bin/python -m streamlit run test/model_test/five_second_capture_test/app.py
```

또는 새 테스트 폴더 안에서 실행:

```bash
cd /Users/terry/Documents/홍익대학교/졸프/mentra_app/golden-sign/test/model_test/five_second_capture_test
../.venv312/bin/python -m streamlit run app.py
```

macOS 환경에서 tensorflow 설치 문제가 있으면 기존 `test/model_test/.venv312` 환경을 그대로 사용하세요.

## 처리 흐름

1. 브라우저 카메라 권한 허용
2. `5초 촬영 시작` 클릭
3. 지정한 capture seconds 동안 프레임 수집
4. MediaPipe Holistic으로 pose/face/hand keypoint 추출
5. OpenPose/AI Hub 호환 JSON 구조로 변환
6. BODY_25 하체 index `10,11,13,14,19,20,21,22,23,24`를 `0,0,0` 처리
7. 전체 처리 프레임 JSON을 `captured_json/`에 저장
8. 실제 모델 입력에 사용된 sampled JSON을 `sampled_30_json/`에 저장
9. `pose_keypoints_2d + hand_left_keypoints_2d + hand_right_keypoints_2d`만 사용해 201차원 feature 생성
10. valid frame을 sequence length로 샘플링하고 LSTM 모델을 한 번만 추론

## 결과 해석

confidence가 0.7 이하이면 최종 결과는 `추론 중`으로 표시됩니다. 이는 모델이 해당 단어를 충분히 확신하지 못했다는 의미입니다.

결과 영역에는 최종 표시 결과, raw top1 label, top1/top2 confidence, margin, 입력 shape, 수집 프레임 수, valid keypoint 프레임 수, 평균 FPS, top-k 확률 표가 표시됩니다.

## JSON 저장

sidebar의 저장 옵션은 다음처럼 구분됩니다.

`save debug output`: 추론 요약/metadata를 기존 단일 JSON으로 저장합니다.

`save captured JSON`: 5초 동안 처리된 전체 프레임의 OpenPose/AI Hub 호환 keypoint JSON을 저장합니다.

`save sampled 30 JSON`: 실제 모델 입력에 사용된 sampled frame JSON을 저장합니다.

`output session name`: 비워두면 timestamp 기반 session 이름을 자동 생성합니다.

저장 위치는 다음입니다.

```text
test/model_test/five_second_capture_test/outputs/json_sessions/session_YYYYMMDD_HHMMSS/
```

세션 폴더 구조:

```text
session_YYYYMMDD_HHMMSS/
├── captured_json/
│   ├── frame_000000_keypoints.json
│   └── ...
├── sampled_30_json/
│   ├── frame_000000_keypoints.json
│   └── ... frame_000029_keypoints.json
├── session_meta.json
├── prediction.json
└── quality_report.json
```

`captured_json/`에는 5초 동안 처리된 전체 프레임 JSON이 저장됩니다. keypoint가 일부 검출되지 않은 프레임도 schema를 유지하며 없는 좌표는 0으로 채웁니다.

`sampled_30_json/`에는 실제 모델 입력에 사용된 프레임 JSON이 저장됩니다. valid frame이 부족해 padding된 경우 마지막 valid frame의 JSON이 반복 저장되고, 각 파일의 `metadata`에 원본 frame index가 남습니다.

`session_meta.json`에는 frame count, FPS, sampled index, mirror 설정, 하체 zero-out index, feature order, input shape 등이 저장됩니다.

`prediction.json`에는 최종 예측 결과, raw top1, top1/top2 confidence, margin, confidence threshold, top-k, input shape가 저장됩니다.

`quality_report.json`에는 pose/face/left hand/right hand가 검출된 프레임 수, both-hands 프레임 수, 처리 해상도, 평균 non-zero ratio, hands/face 누락 경고가 저장됩니다. 앱 화면에서도 같은 품질 요약을 확인할 수 있습니다.

## MediaPipe Full Keypoints

이 테스트는 MediaPipe Holistic으로 5초 동안 pose, face, left hand, right hand keypoint를 모두 추출합니다.

저장되는 JSON은 OpenPose/AI Hub 호환 형식을 유지하며 `face_keypoints_2d` 210, `pose_keypoints_2d` 75, `hand_left_keypoints_2d` 63, `hand_right_keypoints_2d` 63 길이를 갖습니다.

다만 현재 LSTM 모델은 face 좌표 없이 학습되었으므로 모델 입력에는 pose + left hand + right hand만 사용하여 30 x 201 shape를 유지합니다.

face 좌표는 저장 및 시각화 품질 확인용으로 포함됩니다.

MediaPipe face/hand landmark는 OpenPose처럼 점별 confidence가 없으므로, 검출된 face/hand 점은 JSON 저장 시 confidence `1.0`으로 기록합니다. 검출되지 않은 경우에만 해당 배열을 0으로 채웁니다.

## 현재 모델 한계

현재 모델은 face 좌표를 학습 feature에 포함하지 않았으므로, 머리/귀/목처럼 얼굴 주변 위치 정보가 중요한 단어는 혼동될 수 있습니다.

face keypoint는 OpenPose 호환 JSON 구조에는 유지하지만, 모델 입력에는 추가하지 않습니다. 현재 모델 입력은 항상 `25 * 3 + 21 * 3 + 21 * 3 = 201`차원입니다.

MediaPipe FaceMesh는 정상 비교 테스트의 OpenPose face 70점 근사 mapping을 사용해 얼굴 윤곽, 눈썹, 눈, 코, 입 주변 좌표를 저장합니다.

`upper_body_only`는 기본 `True`입니다. 디버깅 시 sidebar에서 끄면 하체 zero-out을 적용하지 않고 confidence 차이를 비교할 수 있습니다.

## 경로 주의사항

앱은 `test/model_test` 경로를 `__file__` 기준으로 자동 계산하므로 예전 `/mentra_app/model_test` 경로를 사용하지 않습니다.

기본 모델 경로는 다음입니다.

```text
test/model_test/models/lstm_tuned_sign_model.keras
```

sidebar의 `model path`에는 절대 경로, golden-sign 루트 기준 상대 경로, `test/model_test` 기준 상대 경로, `five_second_capture_test` 기준 상대 경로를 넣을 수 있습니다.

label map은 다음 순서로 찾습니다.

1. `five_second_capture_test/label_map.json`
2. `test/model_test/json-test/label_map.json`
3. `test/model_test/json-test/label_map.detected.json`
4. 없으면 `class_0`, `class_1` 형식

## Debug 출력

sidebar에서 `save debug output`을 켜면 추론 요약이 아래 경로에 저장됩니다.

```text
test/model_test/five_second_capture_test/outputs/session_YYYYMMDD_HHMMSS.json
```

프레임별 전체 좌표는 파일이 커질 수 있어 기본 저장 대상에서 제외하고, capture 설정, 입력 shape, 프레임 수, FPS, top-k, confidence, preprocess 요약만 저장합니다.
