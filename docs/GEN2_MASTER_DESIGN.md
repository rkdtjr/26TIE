# Gen2 v0.1 Master Design Summary

## 필수 핵심 기술

1. **Launch & Catch**
   - 작은 step 무시 문제와 큰 step overshoot 문제를 동시에 피하기 위해 큰 endpoint를 느리게 발사하고 센서 조건에서 중간 정지한다.

2. **Arc-Tangent Mx/My**
   - Mx/My를 Z press가 아니라 표면 원호 접촉 motion으로 정의한다.

3. **TCP Offset Calibration Mode**
   - 본 실험 전 사전 절차로, 작은 RX/RY 회전 후 Fz 변화와 Z-floating 복구량을 이용해 실제 tip offset을 추정한다.
   - 이 Gen2 initial code에는 calibration 전용 자동 루프는 아직 포함하지 않았고, 본 실험 제어 구조와 분리해 추가할 것을 전제로 한다.

4. **Sensor Ring Buffer**
   - 센서 sample_id/timestamp를 가진 ring buffer를 유지하여 stable을 unique sample 기준으로 판단한다.

5. **Window Average + Variable Span Stable**
   - 단일 샘플이 아니라 최근 N개 unique sample의 평균과 span을 동시에 본다.
   - v0.1에서는 span(max-min)을 force level별 0.3~0.5N으로 가변 적용한다.
   - 기본 규칙: 0N 이상 0.3N, 10N 이상 0.4N, 20N 이상 0.5N.

6. **Adaptive Control Target**
   - adaptive는 다음 control_target만 정하고, 성공 판정은 original CSV target 기준으로 한다.

7. **Adaptive Damping**
   - deadband, gain clamp, max adjust, max total compensation으로 발산을 막는다.

8. **Fz Coupling Guard**
   - Mx/My 중 force가 pre-contact 기준보다 과도하게 커지면 lock/cancel로 방어한다.

9. **Sensor Recovery**
   - baseline 전 home에서 5초 이상 회복 대기한다.

10. **Preflight IK Check**
    - 실제 Gen2 운영 전 추가 권장 기능. 현재 initial code에는 완전 자동 preflight는 아직 들어가지 않았다.

## 선택 기능

- **Gravity LUT**: 기본 OFF. no-contact arc에서 bias가 ±0.1~0.2N 이상이면 추가 적용.


## v0.1 적용 사항

- Stable 판정의 span(max-min) 한계를 force level별로 가변화했다.
- `stable_span_rules_by_force` 설정을 추가했다.
- 기본 규칙은 다음과 같다.

```python
stable_span_rules_by_force = [
    {"min_force_n": 0.0,  "span_limit_n": 0.3},
    {"min_force_n": 10.0, "span_limit_n": 0.4},
    {"min_force_n": 20.0, "span_limit_n": 0.5},
]
```

Stable 판정은 여전히 unique loadcell sample 기반으로 수행한다.

## v0.2 Stable Policy Update

Gen2 v0.2부터 Stable 판정은 모든 축에 동일한 `target ± tolerance`를 적용하지 않는다.

| 대상 | Stable mode | 기준 |
|---|---|---|
| Fx/Fy/Mx/My/Mz | exact_display_ratio | 최근 30개 unique sample 중 target 표시값 90% 이상 |
| Fz <= 10N | exact_display_ratio | 최근 30개 unique sample 중 target 표시값 90% 이상 |
| Fz > 10N | avg_span_slope | force level별 tolerance/span/slope/observe 적용 |

Fz 고하중은 30N까지 진행되며, 실제 관찰상 하중이 커질수록 흔들림과 stress relaxation이 커진다. 따라서 Fz 10N 초과 구간만 평균/Span/Slope 기반 완화 판정을 사용한다. 반대로 Fx/Fy/Mx/My/Mz는 최대 약 4N까지의 실험이므로 target 표시값이 정확히 유지되는지 보는 `exact_display_ratio`를 사용한다.

Fz relaxed rule 초기값:

```python
stable_tolerance_rules_by_force = [
    {"min_force_n": 10.0, "tolerance_n": 0.3},
    {"min_force_n": 20.0, "tolerance_n": 0.4},
    {"min_force_n": 30.0, "tolerance_n": 0.5},
]
stable_span_rules_by_force = [
    {"min_force_n": 10.0, "span_limit_n": 0.3},
    {"min_force_n": 20.0, "span_limit_n": 0.4},
    {"min_force_n": 30.0, "span_limit_n": 0.5},
]
```

또한 target hit 없이 trajectory가 끝난 경우에는 VALID_HOLD/STABLE 검사를 수행하지 않고, 같은 control target으로 다음 trajectory를 이어간다. 이는 첫 번째 0.5mm endpoint에서 아직 접촉하지 않은 상황을 adaptive 실패로 오해하지 않기 위한 방어 로직이다.


# v0.3 추가 설계: Mx/My Opposite-Edge Hinge Arc

기존 arc-tangent 해석은 현재 접촉점 자체를 pivot처럼 잡는 방식으로 오해될 수 있었다. v0.3에서는 Mx/My의 기본 회전 궤적을 다음과 같이 재정의한다.

```text
현재 인덴터 접촉 테두리 = 움직이는 edge
같은 셀 윗면의 반대쪽 테두리 = hinge axis
hinge_distance = 반대쪽 테두리 축과 현재 접촉 테두리 사이 거리
```

계산식은 다음과 같다.

```text
p_tip0 = p_tool0 + R_tool0 * tcp_offset
radial0 = edge_sign * normalize(cross(surface_normal, hinge_axis))
p_hinge = p_tip0 - radial0 * hinge_distance
p_tip(theta) = p_hinge + Rot(hinge_axis, theta) * (radial0 * hinge_distance)
R_tool(theta) = Rot(hinge_axis, theta) * R_tool0
p_tool0(theta) = p_tip(theta) - R_tool(theta) * tcp_offset
```

`tcp_offset_z`는 버니어 측정값인 0.038 m를 기본값으로 유지한다. 이 값은 tool0에서 인덴터 tip까지의 물리적 거리이며, hinge_distance와는 다른 개념이다.

# v0.3 Fz Stable 정책 유지

- Fz ≤ 10N: exact_display_ratio
- Fz > 10N: avg/span/slope relaxed policy
- Non-Fz: 4N 이하 실험이므로 exact_display_ratio

고하중 Fz에서는 20~30N 구간에서 빠른 이완과 흔들림을 고려해 tolerance/span/slope/observe time을 force level별로 완화한다.
