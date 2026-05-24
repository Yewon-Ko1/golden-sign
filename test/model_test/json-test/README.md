# JSON 기반 LSTM 모델 단독 테스트

이 도구는 웹캠/MediaPipe 실시간 파이프라인을 거치지 않고, AI Hub/OpenPose JSON을 `.keras` LSTM 모델에 직접 넣어 예측 결과를 확인합니다. 여러 입력이 계속 `통증`으로 보이는 문제가 모델 자체 문제인지, 웹 연동/좌표 변환 문제인지 분리해서 보기 위한 오프라인 테스트입니다.

## web_baseline_test와의 차이

`web_baseline_test`는 실시간 웹캠 입력과 MediaPipe 변환을 포함합니다. 이 폴더의 스크립트는 학습/검증에 쓰인 JSON 파일 또는 프레임 JSON 폴더만 읽어서 모델 입력을 만들고, 모델의 실제 softmax 확률과 디버깅 정보를 출력합니다.

## 모델 경로

기본 모델 경로는 다음입니다.

```bash
model_test/models/lstm_tuned_sign_model.keras
```

`model_test` 폴더에서 실행하는 것을 권장합니다.

```bash
cd model_test
```

## 노트북에서 확인한 전처리

`lstm_tuning.ipynb` 기준 전처리는 다음과 같습니다.

- 사용 keypoint: `pose_keypoints_2d`, `hand_left_keypoints_2d`, `hand_right_keypoints_2d`
- face keypoint는 학습 feature에 포함하지 않음
- 각 keypoint는 `x, y, confidence`를 그대로 사용
- 전체 포인트를 합친 뒤 confidence가 0보다 큰 점 기준으로 중심 정렬
- `x`, `y`를 visible point의 표준편차 기반 scale로 나눔
- 1프레임 feature dimension: `201`
- 기본 sequence length: `30`
- 긴 시퀀스는 `np.linspace(0, frame_count - 1, seq_len)`로 고르게 샘플링

## Upper-body-only pose mode

MediaPipe Pose는 영상에 하체가 명확히 보이지 않아도 하체 landmark를 추정해 반환할 수 있습니다. 본 테스트는 수어 인식에 필요한 상체, 손, 얼굴, 골반 중심 좌표만 사용하므로 OpenPose BODY_25 기준 하체 keypoint는 confidence 0으로 비활성화합니다.

비활성화 대상:

- Knee
- Ankle
- Toe
- Heel

JSON 배열 길이는 AI Hub / OpenPose 호환성을 위해 그대로 유지합니다.

비활성화되는 BODY_25 index:

```text
10 RKnee
11 RAnkle
13 LKnee
14 LAnkle
19 LBigToe
20 LSmallToe
21 LHeel
22 RBigToe
23 RSmallToe
24 RHeel
```

## 모델 구조 확인

```bash
python json-test/inspect_model.py
```

다른 모델을 쓰려면:

```bash
python json-test/inspect_model.py --model models/lstm_tuned_sign_model.keras
```

## JSON 구조 확인

```bash
python json-test/inspect_json.py --input NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json
```

프레임 폴더도 확인할 수 있습니다.

```bash
python json-test/inspect_json.py --input 01_real_word_keypoint_selected/NIA_SL_WORD0689_REAL01_D
```

## 단일 JSON 테스트

```bash
python json-test/predict_json.py \
  --input NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json \
  --top-k 5 \
  --dump-vector
```

단일 JSON이 1프레임이면 `input_reliability: low_single_frame`으로 표시됩니다. LSTM은 30프레임 시퀀스를 기대하므로 이 결과는 전처리와 shape 확인용으로만 봐야 합니다.

## 프레임 JSON 폴더 테스트

```bash
python json-test/predict_json.py \
  --input 01_real_word_keypoint_selected/NIA_SL_WORD0689_REAL01_D \
  --expected-label 통증 \
  --top-k 5 \
  --save-output
```

상위 폴더 전체를 재귀적으로 돌릴 수도 있습니다.

```bash
python json-test/predict_json.py \
  --input 01_real_word_keypoint_selected \
  --recursive \
  --top-k 5 \
  --save-output
```

`--window-mode center_sample`이 기본값이며, 학습 노트북의 `np.linspace` 샘플링과 같습니다. 연속 30프레임 창을 모두 보고 싶으면 `--window-mode sliding`을 사용합니다.

## label_map 처리

기본적으로 `json-test/label_map.json`을 찾습니다. 현재 파일은 저장된 설정 이미지의 class order를 기준으로 만들었습니다.

```json
{
  "0": "귀",
  "1": "머리",
  "2": "목",
  "3": "다리",
  "4": "통증"
}
```

파일이 없으면 단어명을 임의로 붙이지 않고 `class_0`, `class_1`처럼 class index만 출력합니다.

예시 파일은 `label_map.example.json`입니다. 노트북에서 확인한 후보 label map은 `label_map.detected.json`에도 저장했습니다. 이 후보는 노트북 코드에서 추출한 것이므로 실제 모델 저장 당시 class order와 일치하는지 최종 확인한 뒤 `label_map.json`으로 사용하세요.

```bash
cp json-test/label_map.detected.json json-test/label_map.json
```

## confidence가 낮을 때

낮은 confidence일 때 기본값으로 `통증`을 출력하지 않습니다. `top1_confidence < threshold`이거나 `top1-top2 margin < margin_threshold`이면 최종 결과는 반드시 `인식 불확실`입니다.

기본 기준:

- `--threshold 0.6`
- `--margin-threshold 0.15`

## 저장 결과

`--save-output`을 주면 다음 파일에 append 저장합니다.

```text
json-test/outputs/predictions.csv
json-test/outputs/prediction_debug.jsonl
```

CSV에는 top1/top2, margin, zero ratio, 입력 신뢰도 등이 저장됩니다. JSONL에는 전처리 통계와 raw probability가 더 자세히 남습니다.

## 정답 여부 확인

`--expected-label`을 주면 예측 결과가 정답인지 함께 출력합니다.

```bash
python json-test/predict_json.py \
  --input 01_real_word_keypoint_selected/NIA_SL_WORD0689_REAL01_D \
  --expected-label 통증 \
  --top-k 5
```

폴더명이 `NIA_SL_WORD0689_REAL01_D`처럼 노트북의 word id와 맞으면 expected label을 자동 추정합니다.

- `top1_matches_expected`: softmax top1 라벨이 정답과 같은지
- `final_matches_expected`: threshold/margin을 통과한 최종 결정이 정답과 같은지

confidence가 낮아 `final_decision: 인식 불확실`이 되면 top1이 정답과 같더라도 `final_matches_expected`는 `False`입니다.

## 결과 해석

1. 학습/검증 JSON을 넣었는데도 계속 `통증`이 나오면 모델 학습 실패, label map 오류, 학습 전처리와 추론 전처리 불일치 가능성이 큽니다.
2. 학습/검증 JSON은 잘 맞는데 웹캠 추출 JSON만 틀리면 MediaPipe와 OpenPose 좌표 분포 차이, 좌표 변환 오류, 손 keypoint 누락 가능성이 큽니다.
3. confidence가 0.2~0.3 수준인데 top1이 `통증`이면 모델이 통증을 확신한 것이 아니라 낮은 확률 중 가장 높은 클래스가 통증일 수 있습니다. 이 경우 최종 결과는 `인식 불확실`로 보는 것이 맞습니다.

## 다음 단계

먼저 `inspect_model.py`로 모델 input shape이 `(None, 30, 201)`인지 확인하세요. 그 다음 학습/검증 JSON 폴더를 `predict_json.py`로 넣어 모델 자체가 정상인지 확인하고, 정상이라면 웹캠/MediaPipe 출력 JSON의 feature 분포를 이 도구의 `[PREPROCESS]` 출력과 비교하면 됩니다.
