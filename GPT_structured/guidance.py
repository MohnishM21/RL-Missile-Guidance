import numpy as np


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PNInterceptor:

    def __init__(self, x, y, speed, pn_gain):
        self.x = x
        self.y = y
        self.speed = speed
        self.pn_gain = pn_gain
        self.heading = 0.0

    def step(self, target_x, target_y, target_vx, target_vy, dt):

        dx = target_x - self.x
        dy = target_y - self.y

        range_val = np.hypot(dx, dy)

        los_angle = np.arctan2(dy, dx)

        rel_vx = target_vx - self.speed * np.cos(self.heading)
        rel_vy = target_vy - self.speed * np.sin(self.heading)

        los_rate = (dx * rel_vy - dy * rel_vx) / (range_val ** 2 + 1e-6)

        closing_velocity = -(
            dx * rel_vx + dy * rel_vy
        ) / (range_val + 1e-6)

        turn_rate = self.pn_gain * closing_velocity * los_rate / max(self.speed, 1e-6)

        self.heading += turn_rate * dt
        self.heading = wrap_angle(self.heading)

        self.x += self.speed * np.cos(self.heading) * dt
        self.y += self.speed * np.sin(self.heading) * dt
