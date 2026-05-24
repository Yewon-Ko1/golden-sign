# Golden Sign 5초 단일 동작 테스트

실시간 sliding window를 사용하지 않고, 5초 동안 하나의 동작을 촬영한 뒤 한 번만 추론하는 테스트입니다.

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
7. `pose_keypoints_2d + hand_left_keypoints_2d + hand_right_keypoints_2d`만 사용해 201차원 feature 생성
8. valid frame을 sequence length로 샘플링하고 LSTM 모델을 한 번만 추론

## 결과 해석

confidence가 0.7 이하이면 최종 결과는 `추론 중`으로 표시됩니다. 이는 모델이 해당 단어를 충분히 확신하지 못했다는 의미입니다.

결과 영역에는 최종 표시 결과, raw top1 label, top1/top2 confidence, margin, 입력 shape, 수집 프레임 수, valid keypoint 프레임 수, 평균 FPS, top-k 확률 표가 표시됩니다.

## 현재 모델 한계

현재 모델은 face 좌표를 학습 feature에 포함하지 않았으므로, 머리/귀/목처럼 얼굴 주변 위치 정보가 중요한 단어는 혼동될 수 있습니다.

face keypoint는 OpenPose 호환 JSON 구조에는 유지하지만, 모델 입력에는 추가하지 않습니다. 현재 모델 입력은 항상 `25 * 3 + 21 * 3 + 21 * 3 = 201`차원입니다.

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
