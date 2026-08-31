# EXP2 scenarios

각 CSV는 한 축/방향 조건만 실행합니다.

컬럼:

```csv
step_id,pose_name,axis,direction,motion_type,motion_axis,motion_sign,target_loadcell_n,hold_time_s,pre_wait_s
```

- Fx/Fy/Fz/Mz: `linear,Z,-`
- Mx+: `rotation,RY,-`
- Mx-: `rotation,RY,+`
- My+: `rotation,RX,-`
- My-: `rotation,RX,+`
