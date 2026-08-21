"""
Máy trạng thái hữu hạn (Finite State Machine - FSM) Điều hướng Smart City trên JetRacer.
Triển khai logic ra quyết định theo luật giao thông: biển hiệu lệnh, biển cấm, đèn tín hiệu đỏ/xanh, vạch dừng và đích.
"""

import time
from enum import Enum, auto
from typing import Dict, Any, Tuple
from config.settings import (
    DEFAULT_CHOICE_NO_LEFT, DEFAULT_CHOICE_NO_RIGHT,
    TURN_EXECUTION_DURATION_SEC, STRAIGHT_EXECUTION_DURATION_SEC,
    NORMAL_SPEED, APPROACH_SPEED, INTERSECTION_TURN_SPEED, STOP_SPEED
)


class FSMState(Enum):
    LANE_FOLLOWING = auto()           # Chạy bám làn đường tiêu chuẩn
    APPROACHING_INTERSECTION = auto() # Tiến vào giao lộ / Giảm tốc & Phân tích hướng
    WAITING_FOR_GREEN = auto()        # Dừng trước vạch dừng chờ đèn xanh
    EXECUTING_INTERSECTION = auto()   # Thực hiện hành động rẽ qua giao lộ
    ARRIVED_GOAL = auto()             # Đã tới đích và dừng xe hoàn toàn
    STUCK_RECOVERY = auto()           # Trạng thái cứu hộ kẹt lề (chạy lùi + đánh lái ngược)


class SmartCityFSM:
    def __init__(self):
        self.state = FSMState.LANE_FOLLOWING
        self.current_decision = "straight"  # Quyết định hướng: "straight", "left", "right"
        self.active_sign_name = "none"
        self.active_sign_conf = 0.0
        self.state_enter_time = time.time()
        self.maneuver_duration = STRAIGHT_EXECUTION_DURATION_SEC
        
        # Biến theo dõi kẹt lề
        self.stuck_start_time = None
        self.stuck_steering = 0.0

    def _set_state(self, new_state: FSMState):
        if self.state != new_state:
            print(f"[FSM] Chuyển trạng thái: {self.state.name} -> {new_state.name}")
            self.state = new_state
            self.state_enter_time = time.time()

    def resolve_sign_decision(self, sign_det: Dict[str, Any]) -> str:
        """
        Xử lý quy tắc ra quyết định tại giao lộ:
        - Biển hiệu lệnh (Bắt buộc): sign_straight -> straight, sign_turn_left -> left, sign_turn_right -> right.
        - Biển cấm (Loại trừ): sign_no_left -> chọn [straight, right], sign_no_right -> chọn [straight, left].
        """
        if sign_det is None:
            return "straight"

        cname = sign_det["class_name"]
        
        # 1. Biển hiệu lệnh & Biển chỉ dẫn
        if cname == "sign_straight" or cname == "sign_one_way":
            return "straight"
        elif cname == "sign_turn_left":
            return "left"
        elif cname == "sign_turn_right":
            return "right"

        return "straight"

    def update(self, scene: Dict[str, Any], lane_steering: float) -> Tuple[float, float, str, str]:
        """
        Cập nhật trạng thái FSM dựa vào dữ liệu khung hình thị giác và góc lái bám làn.
        Trả về tuple: (góc_lái_target, tốc_độ_target, quyết_định_hướng, sự_kiện)
        """
        now = time.time()
        event = "none"
        sign_det = scene.get("sign")
        traffic_light = scene.get("traffic_light")
        stop_line_near = scene.get("stop_line_near", False)
        arrived_goal = scene.get("arrived_goal", False)

        if sign_det:
            self.active_sign_name = sign_det["class_name"]
            self.active_sign_conf = sign_det.get("temporal_confidence", sign_det["confidence"])
        else:
            self.active_sign_name = "none"
            self.active_sign_conf = 0.0

        # Kiểm tra mục tiêu về đích toàn cục
        if arrived_goal:
            self._set_state(FSMState.ARRIVED_GOAL)

        # -------------------------------------------------------------
        # Vòng lặp logic chuyển trạng thái Máy Trạng Thái FSM
        # -------------------------------------------------------------
        if self.state == FSMState.LANE_FOLLOWING:
            steering = lane_steering
            throttle = NORMAL_SPEED

            # Kiểm tra kẹt lề (chém góc)
            if abs(lane_steering) > 0.85:
                if self.stuck_start_time is None:
                    self.stuck_start_time = now
                elif now - self.stuck_start_time > 1.5:
                    self.stuck_steering = lane_steering
                    self.stuck_start_time = None
                    self._set_state(FSMState.STUCK_RECOVERY)
                    event = "Phát hiện KẸT lề -> Kích hoạt Lùi cứu hộ"
                    return steering, throttle, self.current_decision, event
            else:
                self.stuck_start_time = None

            # Phát hiện giao lộ / biển báo / vạch dừng / đèn đỏ sắp tới
            if sign_det is not None or stop_line_near or (traffic_light and traffic_light["class_name"] == "traffic_light_red"):
                self.current_decision = self.resolve_sign_decision(sign_det)
                event = f"Phát hiện {self.active_sign_name}, Quyết định={self.current_decision}"
                self._set_state(FSMState.APPROACHING_INTERSECTION)

        elif self.state == FSMState.APPROACHING_INTERSECTION:
            steering = lane_steering
            throttle = APPROACH_SPEED

            # Cập nhật quyết định nếu phát hiện biển báo rõ ràng hơn
            if sign_det:
                self.current_decision = self.resolve_sign_decision(sign_det)

            # Kiểm tra tín hiệu đèn giao thông
            is_red = traffic_light and traffic_light["class_name"] == "traffic_light_red"
            if is_red and stop_line_near:
                event = "Đèn đỏ & Vạch dừng -> Dừng xe chờ đèn"
                self._set_state(FSMState.WAITING_FOR_GREEN)
            elif stop_line_near or (now - self.state_enter_time > 1.5):
                # Đèn xanh hoặc không có đèn đỏ -> Chuyển sang thực thi rẽ qua giao lộ
                event = f"Tiến vào Giao lộ -> Thực hiện {self.current_decision}"
                if self.current_decision in ["left", "right"]:
                    self.maneuver_duration = TURN_EXECUTION_DURATION_SEC
                else:
                    self.maneuver_duration = STRAIGHT_EXECUTION_DURATION_SEC
                self._set_state(FSMState.EXECUTING_INTERSECTION)

        elif self.state == FSMState.WAITING_FOR_GREEN:
            steering = 0.0
            throttle = STOP_SPEED
            
            # Kiểm tra đèn chuyển sang Xanh
            is_green = traffic_light and traffic_light["class_name"] == "traffic_light_green"
            no_red = traffic_light is None or traffic_light["class_name"] != "traffic_light_red"
            
            if is_green or (no_red and (now - self.state_enter_time > 0.5)):
                event = "Đèn XANH -> Bắt đầu thực thi hành trình qua giao lộ"
                if self.current_decision in ["left", "right"]:
                    self.maneuver_duration = TURN_EXECUTION_DURATION_SEC
                else:
                    self.maneuver_duration = STRAIGHT_EXECUTION_DURATION_SEC
                self._set_state(FSMState.EXECUTING_INTERSECTION)

        elif self.state == FSMState.EXECUTING_INTERSECTION:
            throttle = INTERSECTION_TURN_SPEED

            # Áp dụng góc đánh lái tương đối qua giao lộ
            if self.current_decision == "left":
                steering = -0.75  # Rẽ trái
            elif self.current_decision == "right":
                steering = 0.75   # Rẽ phải
            else:
                steering = lane_steering  # Đi thẳng

            # Kiểm tra bộ đếm thời gian hoàn thành hành vi rẽ
            if now - self.state_enter_time >= self.maneuver_duration:
                event = "Hoàn thành rẽ -> Tiếp tục bám làn đường"
                self._set_state(FSMState.LANE_FOLLOWING)

        elif self.state == FSMState.ARRIVED_GOAL:
            steering = 0.0
            throttle = STOP_SPEED
            event = "VỀ ĐÍCH: Dừng xe hoàn toàn trong Vùng Kết Thúc"

        elif self.state == FSMState.STUCK_RECOVERY:
            recovery_elapsed = now - self.state_enter_time
            if recovery_elapsed < 1.0:
                # Giai đoạn 1: Lùi xe và đánh lái ngược chiều
                steer_dir = -1.0 if self.stuck_steering > 0 else 1.0
                steering = steer_dir * 1.0
                throttle = -0.3  # Tốc độ lùi
                event = "Đang lùi lại và đánh lái ngược chiều..."
            elif recovery_elapsed < 1.5:
                # Giai đoạn 2: Phanh/Dừng lại 0.5s để thân xe ổn định
                steering = 0.0
                throttle = 0.0
                event = "Dừng lại sau khi lùi..."
            else:
                # Hoàn tất cứu hộ
                self._set_state(FSMState.LANE_FOLLOWING)
                steering = lane_steering
                throttle = NORMAL_SPEED
                event = "Hoàn tất cứu hộ -> Trở lại bám làn"

        return steering, throttle, self.current_decision, event
