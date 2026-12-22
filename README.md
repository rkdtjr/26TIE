# 26TIE

UR 로봇으로 MRE-Skin 센서에 힘과 토크를 인가하여 데이터를 수집하고, 학습된 MLP 모델의 추론 결과를 GUI로 확인하는 프로젝트입니다. 로드셀 1채널과 Hall 센서 12채널을 시리얼 통신으로 수신하며, 로봇은 ROS 2와 MoveIt으로 제어합니다.

## 개발 환경 구성

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements_pip.txt pyserial
```

- `requirements_pip.txt`: 모델 추론용 최소 패키지. pyserial은 포함되지 않아 별도 설치 필요
- `requirements.txt`: Windows용 conda 환경 전체 목록. pip 설치에는 사용 불가
- 로봇 제어: ROS 2, MoveIt, UR 드라이버 실행 환경 필요
- GUI: Tkinter 필요

## 실행 방법

모든 명령은 프로젝트 최상위 폴더에서 실행합니다.

### 데모 GUI

| 파일 | 로봇 힘 제어 | 모델 추론 | Hall 표시값 |
| --- | --- | --- | --- |
| `run_demo_gui.py` | 없음 | v5 모델 | 변화율(%) |
| `run_demo_gui_zscore.py` | 없음 | zscore 모델 | z-score |
| `run_demo_gui_v02_robot_control.py` | 있음 | 없음 | 센서값 |
| `run_demo_gui_v08_force_feedback_hold.py` | 있음 | 없음 | 변화율(%) |

`run_demo_gui_zscore.py`는 `--dummy` 옵션으로 센서 없이 모의 센서값을 사용할 수 있습니다.

```bash
python3 run_demo_gui_zscore.py --dummy
```

### 데이터 수집

수집 전에 센서 수신 상태를 확인하고, 필요한 경우 축별 Home Pose를 저장합니다. 저장 위치는 `config/home_poses/`입니다.

```bash
python3 tools/check_loadcell.py --port /dev/ttyUSB0
python3 tools/check_mre.py --port /dev/ttyUSB2
python3 tools/save_pose.py pose_Fz
```

EXP2는 단일 축 시나리오를 반복 수행합니다.

```bash
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_0p1N.csv --repeat 1
```

EXP3는 여러 시나리오의 축과 목표 힘을 섞어 수행합니다.

```bash
python3 run_probe_exp3_mixed.py --scenario-dir scenarios/exp2 --repeat 3 --seed 42
```

두 스크립트의 MRE 센서 포트 기본값은 `/dev/ttyUSB2`이며, `tools/`의 센서 확인 스크립트는 `/dev/ttyUSB1`입니다. 실제 연결에 맞게 `--mre-port` 또는 `--port`로 지정해야 합니다. 수집 결과는 `logs/`에 저장되며 Git에서 제외됩니다.

## 주요 파일 구성

- `probe_app/`: 센서 수신, 로봇 제어, 힘 인가 실험, CSV 저장 모듈
- `inference_ai_class.py`, `inference_ai_class_zscore.py`: 분류·회귀 모델 추론
- `models/`: 학습된 MLP 모델. `change_rate` 모델을 불러오는 코드는 현재 없음
- `scenarios/exp2/`: 본 실험 시나리오
- `scenarios/test/`: 동작 확인용 시나리오
- `tools/`: 센서 확인, Home Pose 저장 등 보조 스크립트
- `docs/GEN2_MASTER_DESIGN.md`: 제어 구조와 안정 판정 기준
