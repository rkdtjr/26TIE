# -*- coding: utf-8 -*-

import math

from typing import Tuple


class QuaternionUtils:
    """
    quaternion 계산 함수 모음.

    ROS quaternion 순서:
        x, y, z, w
    """

    @staticmethod
    def normalize(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x, y, z, w = q
        norm = math.sqrt(x * x + y * y + z * z + w * w)

        if norm <= 0:
            return 0.0, 0.0, 0.0, 1.0

        return x / norm, y / norm, z / norm, w / norm

    @staticmethod
    def multiply(
        q1: Tuple[float, float, float, float],
        q2: Tuple[float, float, float, float]
    ) -> Tuple[float, float, float, float]:
        """
        quaternion 곱셈.
        q = q1 * q2
        """

        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2

        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

        return QuaternionUtils.normalize((x, y, z, w))

    @staticmethod
    def from_axis_angle(
        axis: Tuple[float, float, float],
        angle_rad: float
    ) -> Tuple[float, float, float, float]:
        """
        axis-angle을 quaternion으로 변환.
        """

        ax, ay, az = axis
        norm = math.sqrt(ax * ax + ay * ay + az * az)

        if norm <= 0:
            return 0.0, 0.0, 0.0, 1.0

        ax /= norm
        ay /= norm
        az /= norm

        half = angle_rad / 2.0
        s = math.sin(half)
        c = math.cos(half)

        return QuaternionUtils.normalize((ax * s, ay * s, az * s, c))

    @staticmethod
    def axis_to_vector(axis_name: str) -> Tuple[float, float, float]:
        """
        문자열 회전축을 벡터로 변환.
        """

        axis = axis_name.lower()

        if axis in ["rx", "x"]:
            return 1.0, 0.0, 0.0

        if axis in ["ry", "y"]:
            return 0.0, 1.0, 0.0

        if axis in ["rz", "z"]:
            return 0.0, 0.0, 1.0

        raise ValueError(f"알 수 없는 rotation_axis: {axis_name}")

    @staticmethod
    def rotate_vector(
        q: Tuple[float, float, float, float],
        v: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        """
        quaternion q로 벡터 v를 회전시킨 결과를 반환.
        """

        qx, qy, qz, qw = QuaternionUtils.normalize(q)
        vx, vy, vz = v

        r00 = 1 - 2 * (qy * qy + qz * qz)
        r01 = 2 * (qx * qy - qz * qw)
        r02 = 2 * (qx * qz + qy * qw)

        r10 = 2 * (qx * qy + qz * qw)
        r11 = 1 - 2 * (qx * qx + qz * qz)
        r12 = 2 * (qy * qz - qx * qw)

        r20 = 2 * (qx * qz - qy * qw)
        r21 = 2 * (qy * qz + qx * qw)
        r22 = 1 - 2 * (qx * qx + qy * qy)

        out_x = r00 * vx + r01 * vy + r02 * vz
        out_y = r10 * vx + r11 * vy + r12 * vz
        out_z = r20 * vx + r21 * vy + r22 * vz

        return out_x, out_y, out_z