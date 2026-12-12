# Week 14. 자율주행 정책 개선

## 1. 프로젝트 목표

TinyTrack 환경에서 PilotNet 기반 자율주행 정책의 취약점을 분석하고, 모방학습 및 강화학습을 통해 외란 복구 능력, 고속 주행 성능, 극한 환경 대응 능력을 개선한다.

## 2. 개발 환경

- GPU: NVIDIA GeForce RTX 3060 Ti 8GB
- Python: 3.10.12
- PyTorch: 2.7.1+cu128
- TinyTrack: 0.3.1
- IDE: VSCode / Jupyter Notebook
- Deployment: ONNX FP32

## 3. 정책 개선 과정

- v_start: 기존 Week 13 정책 평가
- v1~v3: DAgger 기반 외란 복구 능력 개선
- v4: 속도 랜덤화
- v5~v6: 복합 환경 DAgger 및 저학습률 미세조정
- v7: 선형 조향 Gain 조정
- v8: 비선형 조향 Gain 조정
- v9~v10: PPO 강화학습
- v11: 가중치 보간
- v12: 시각적 일반화 성능 분석
- v13: Domain Distillation

최종 선정 모델: **v9_ppo_15360**

## 4. 평가 프로토콜

- 공개 트랙: A, B, C
- 랜덤 트랙 시드: 101, 202
- 스타일 시드: 7
- 탐색 평가: Seed 0, Episode 1
- 확정 평가: Seed 0/1/2, Episode 2
- 환경 설정: tt.level_eval_kwargs

## 5. 최종 성능

| Level | 시작 정책 | 최종 정책 | 변화 |
|---|---:|---:|---:|
| L1 | 88.5 | 89.4 | +0.9 |
| L2 | 63.7 | 83.7 | +20.0 |
| L3 | 86.4 | 86.1 | -0.3 |
| L4 | 15.0 | 84.8 | +69.8 |
| L5 | 23.6 | 71.4 | +47.8 |
| L1~L4 평균 | 63.40 | 86.00 | +22.60 |
| L1~L5 평균 | 55.44 | 83.08 | +27.64 |

동일한 확정 평가 프로토콜을 기준으로 비교하였다. 평균 점수는 레벨별 점수의 단순 산술평균이다.

## 6. 주요 확정 평가 결과

| Version | L1 | L2 | L3 | L4 | L5 |
|---|---:|---:|---:|---:|---:|
| v_start | 88.5 | 63.7 | 86.4 | 15.0 | 23.6 |
| v2_dagger | 89.0 | 80.4 | 87.3 | 83.8 | 53.6 |
| v7_gain105 | 89.1 | 83.7 | 87.4 | 83.8 | 54.7 |
| v8_nonlinear15 | 89.2 | 83.8 | 87.6 | 83.8 | 54.7 |
| v9_ppo_15360 | 89.4 | 83.7 | 86.1 | 84.8 | 71.4 |
| v10_ppo_15360 | 89.1 | 83.5 | 86.8 | 72.6 | 54.0 |

v9 정책은 v8 정책의 L1~L4 평균 성능을 거의 유지하면서 L5 성능을 16.7점 개선하여 최종 정책으로 선정하였다.

## 7. PPO 학습 설정

| Parameter | Value |
|---|---:|
| Training Seed | 109 |
| Number of Environments | 10 |
| Rollout Length | 64 |
| Mini Batch Size | 128 |
| PPO Epochs | 2 |
| Gamma | 0.99 |
| GAE Lambda | 0.95 |
| PPO Clip | 0.2 |
| Actor Learning Rate | 5e-5 |
| Critic Learning Rate | 3e-4 |
| BC Coefficient | 0.5 |
| Critic Warmup | 8 iterations |
| Total Steps | 24320 |
| Selected Checkpoint | 15360 |

## 8. Paired Comparison

| Level | 비교 정책 | Seed 0 | Seed 1 | Seed 2 | 평균 변화 |
|---|---|---:|---:|---:|---:|
| L2 | v_start → v9 | +28.33 | +13.86 | +17.80 | +20.00 |
| L4 | v_start → v9 | +67.84 | +75.79 | +65.73 | +69.79 |
| L5 | v8 → v9 | +24.65 | +9.54 | +15.96 | +16.72 |

세 비교 항목에서 모든 평가 시드의 성능 향상을 확인하였다.

## 9. Improvement Curve

![Improvement Curve](week14/improvement_curve.png)

개선 곡선은 각 버전의 마지막 평가 기록을 사용하였다. 탐색 평가와 확정 평가가 혼재하므로 최종 정책 선정은 동일 프로토콜의 확정 평가 결과를 기준으로 하였다.

## 10. Deployment Check

| Item | Result |
|---|---|
| Input Name | image |
| Input Shape | (N, 3, 66, 200) |
| Output Name | steer |
| Output Shape | (N, 1) |
| Dynamic Batch | PASS |
| Finite Check | PASS |
| Range Check | PASS |
| Model Size | 989 KB |
| Latency Budget | 33 ms |
| Deployment | PASS |

실제 p99 추론 지연시간은 self_eval.json에 기록하였다.

## 11. 실패 실험 및 한계

DAgger 3회차에서는 L2 성능이 향상되었으나 L4 성능이 크게 하락하여 2회차 정책으로 복귀하였다.

속도 랜덤화, 복합 환경 DAgger, 저학습률 미세조정, 가중치 보간 및 Domain Distillation에서도 일부 레벨의 성능 하락이 확인되었다. 실패한 실험 결과는 experiments.csv에 보존하였다.

추가 일반화 실험에서는 새로운 스타일에 대한 성능 저하가 관찰되었다. 따라서 시각적 분포 변화에 대한 강건성 확보가 향후 개선 과제로 남아 있다.

일부 실험은 복합적인 변경을 포함하므로 개별 요소의 독립적인 효과로 단정하지 않는다.

## 12. 실행 순서

1. 프로젝트 루트에서 Python 가상환경을 활성화하고 TinyTrack 및 필요한 라이브러리를 준비한다.
2. Week 7의 my_policy_v2.pt, my_dataset_v2.npz와 Week 13의 my_policy_w13.onnx를 기존 outputs 경로에 준비한다.
3. 프로젝트 루트를 작업 디렉터리로 유지하고 week14/improve.ipynb를 순서대로 실행한다.

전체 학습을 재실행하기 전에 기존 outputs 폴더를 백업해야 한다. 학습 데이터와 중간 산출물은 제출 파일에서 제외하였으며, 새로운 환경에서의 전체 재실행 검증은 수행하지 않았다.

## 13. 제출 파일

| File | Description |
|---|---|
| week14/improve.ipynb | 정책 개선 실험 노트북 |
| week14/experiments.csv | 전체 실험 기록 |
| week14/final_paired_comparison.csv | 짝지은 비교 결과 |
| week14/improvement_curve.png | 정책 개선 곡선 |
| week14/my_policy_best.onnx | 최종 배포 모델 |
| week14/self_eval.json | 최종 자가 평가 및 배포 검사 |

## 14. 제출 이후 심화 연구 · v30

기존 14주차 제출 모델은 **v9_ppo_15360**이며 위 제출 기록과 `week14/` 파일을 그대로 보존했다. 후속 연구에서는 영상 한 장을 입력으로 복구 조향과 미세 조향을 결합했다. 동일 조건으로 다시 평가한 결과, L1~L4 평균은 86.01점에서 **91.28점**으로, L5는 71.41점에서 **87.51점**으로 올랐다. 후속 연구의 평균은 반올림 전 원자료로 계산했다.

기존 v9는 교수님이 제공한 사전 학습 가중치를 6주차에 미세조정한 뒤 7주차와 14주차 DAgger, PPO를 거쳐 만든 모델이다. 후속 연구에서는 v9를 성능 비교에 사용했다.

v30의 두 CNN은 무작위 초기화로 학습한 v28 가중치에서 출발했다. 교수님 가중치와 v9 가중치를 사용하지 않았고, v9의 예측값을 이용한 지식 증류나 의사 라벨 학습도 하지 않았다. 조향 정답은 합성한 주행 상태에 제어식을 적용해 계산했다. OpenAI Codex를 활용해 실험 설계, 코드 작성, GPU 학습 실행, ONNX 변환, 평가와 검증을 자동화했다.

[심화 연구 및 재현 방법](advanced_experiments/) · [최종 보고서](advanced_experiments/final_report.md) · [v1~v30 연구 기록](advanced_experiments/research_log.md) · [v30 ONNX](advanced_experiments/best_model.onnx)
