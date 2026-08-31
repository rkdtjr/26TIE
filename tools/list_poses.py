#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POSE_DIR = PROJECT_ROOT / "config" / "home_poses"

files = sorted(POSE_DIR.glob('home_pose_*.json'))
if not files:
    print(f'저장된 pose 파일이 없습니다: {POSE_DIR}')
else:
    for p in files:
        name = p.stem.replace('home_pose_', '', 1)
        print(f'{name:20s} -> {p.relative_to(PROJECT_ROOT)}')
