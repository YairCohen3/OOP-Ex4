"""Game-style manual driving (24 Dec. 2026): keys held down, not pressed step by step.

Gas held: the car drives at a set throttle; let go: the throttle is off (it rolls to a stop).
Brake held while going forward: a short pulse backward (that brakes the car), a moment of
neutral, then backward for as long as it is held. Steering held: the wheel turns toward full
lock at a set rate; let go: back to straight at the same rate.

The old manual mode stepped the throttle 5% a press from 0: the car moves only from about
11.5%, so nothing happened for the first presses.
"""


class ManualPad:
    def __init__(self, car_cfg: dict | None = None):
        c = car_cfg or {}
        self.gas_pct = float(c.get("manual_gas_pct", 14.0))          # throttle while gas is held
        self.reverse_pct = float(c.get("manual_reverse_pct", 20.0))  # backward while brake is held
        self.brake_pct = float(c.get("manual_brake_pct", 30.0))      # the braking pulse (backward)
        self.brake_time = float(c.get("manual_brake_time", 0.3))     # ...this long
        self.neutral_time = float(c.get("manual_neutral_time", 0.2))  # then neutral before backward
        self.steer_rate = float(c.get("manual_steer_rate", 300.0))   # wheel % per second
        self.wheel = 50.0
        self.speed = 0.0
        self.forward_for = 0.0      # how long ago gas was last held (s): still rolling forward?
        self.brake_t = None         # time since the brake was pressed (None: not held)

    def reset(self):
        self.wheel, self.speed, self.forward_for, self.brake_t = 50.0, 0.0, 99.0, None

    def update(self, gas: bool, brake: bool, steer: float, dt: float):
        """steer: -1 (left) .. 1 (right). Returns (wheel %, speed %)."""
        dt = max(0.0, min(dt, 0.5))
        goal = 50.0 + 50.0 * max(-1.0, min(1.0, steer))      # wheel 0 = full left, 100 = full right
        step = self.steer_rate * dt
        self.wheel += max(-step, min(step, goal - self.wheel))
        if gas and not brake:
            self.speed, self.brake_t, self.forward_for = self.gas_pct, None, 0.0
        elif brake:
            if self.brake_t is None:
                # rolling forward (gas held within the last second): brake first
                self.brake_t = 0.0 if self.forward_for < 1.0 else self.brake_time
            else:
                self.brake_t += dt
            if self.brake_t < self.brake_time:
                self.speed = -self.brake_pct
            elif self.brake_t < self.brake_time + self.neutral_time:
                self.speed = 0.0
            else:
                self.speed = -self.reverse_pct
            self.forward_for = 99.0
        else:
            self.speed, self.brake_t = 0.0, None
            self.forward_for += dt
        return round(self.wheel, 1), self.speed
