# Test scenarios

짧은 안전 테스트용 CSV입니다.

## Low-force checks

```bash
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_0p1N.csv --repeat 1 --no-mre
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_0p2N.csv --repeat 1 --no-mre
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_two_steps_0p1_0p2N.csv --repeat 1 --no-mre
```

## High-force checks for v7 adaptive scaling

10N, 20N, 30N은 반드시 순서대로 확인하세요.

```bash
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_10N.csv --repeat 1 --no-mre
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_20N.csv --repeat 1 --no-mre
python3 run_probe_exp2_csv.py --scenario scenarios/test/Fz_once_30N.csv --repeat 1 --no-mre
```

로그에서 `force_level`, `force_scale`, `refine_scale`, `flips`를 확인하면 고하중 구간에서 이동량이 얼마나 줄어드는지 볼 수 있습니다.
