import math

class PlayerKinematics:
    def __init__(self):
        self.history = []
        self.total_distance = 0.0
        self.top_speed = 0.0

    def update(self, timestamp_ms: int, map_x: int, map_y: int):
        # 640x975 pixels = 6.40m x 9.75m (100 pixels = 1 meter)
        m_x, m_y = map_x / 100.0, map_y / 100.0
        time_s = timestamp_ms / 1000.0

        v = 0.0
        if self.history:
            dt = time_s - self.history[-1]['t']
            if dt > 0:
                dx = m_x - self.history[-1]['x']
                dy = m_y - self.history[-1]['y']
                step_dist = math.hypot(dx, dy)
                raw_v = step_dist / dt
                
                # Clamp physically impossible spikes (> 12 m/s)
                if raw_v <= 12.0:
                    prev_v = self.history[-1]['v']
                    v = 0.6 * prev_v + 0.4 * raw_v
                    
                    # Only add to distance if moving purposefully (filter out jitter)
                    if v > 0.15:
                        self.total_distance += step_dist
                        
                    if v > self.top_speed:
                        self.top_speed = v
                else:
                    v = self.history[-1]['v']

        self.history.append({'t': time_s, 'x': m_x, 'y': m_y, 'v': v})
        if len(self.history) > 10:
            self.history.pop(0)

    def get_stats(self) -> dict:
        return {
            'velocity': self.history[-1]['v'] if self.history else 0.0,
            'distance': self.total_distance,
            'top_speed': self.top_speed
        }


class MatchDirector:
    def __init__(self):
        self.p1 = PlayerKinematics()
        self.p2 = PlayerKinematics()

    def analyze(self, timestamp_ms: int, p1_pos, p2_pos):
        if p1_pos:
            self.p1.update(timestamp_ms, p1_pos[0], p1_pos[1])
        if p2_pos:
            self.p2.update(timestamp_ms, p2_pos[0], p2_pos[1])
        return self.p1.get_stats(), self.p2.get_stats()