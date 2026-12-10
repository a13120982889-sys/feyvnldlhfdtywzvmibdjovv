# -*- coding: utf-8 -*-
"""ROI 工具：按玩家位置裁剪攻击范围窗口，供预览显示使用。"""

def attack_box_bounds(player, radius, height):
    x, y, width, player_height = map(int, player)
    center_x = x + width // 2
    top = y + player_height // 2 - height // 2
    return center_x - radius, top, center_x + radius, top + height


class ROIManager:
    def __init__(self, width=500, height=250):
        self.width = width
        self.height = height

    def get_roi(self, frame, player):
        """以玩家坐标为中心裁剪 ROI；无玩家时取画面中心。"""
        h, w = frame.shape[:2]
        if player is None:
            x, y = w // 2, h // 2
        else:
            x, y = player
        x1 = max(0, int(x - self.width / 2))
        y1 = max(0, int(y - self.height / 2))
        x2 = min(w, x1 + self.width)
        y2 = min(h, y1 + self.height)
        return frame[y1:y2, x1:x2]
