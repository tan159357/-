from maix._maix.image import COLOR_BLUE, COLOR_RED


class RectangleTracer:
    def __init__(self):
        # 每条边划分多少个循迹点
        # 越大运动越平滑，但绕一圈时间越长
        self.steps_per_edge = 25
        # 每帧前进多少个点
        self.step_speed = 1
        # 当前循迹点序号
        self.trace_index = 0
    def update(self, img, rectangle_points):
        """
        沿矩形四条边生成蓝色循迹动画。

        rectangle_points顺序：
        左上、右上、右下、左下。
        """
        trace_points = self._make_trace_points(
            rectangle_points
        )
        if len(trace_points) == 0:
            return None
        # 防止序号超过轨迹长度
        if self.trace_index >= len(trace_points):
            self.trace_index = 0
        # 绘制已经经过的蓝色轨迹
        for i in range(1, self.trace_index + 1):
            x1, y1 = trace_points[i - 1]
            x2, y2 = trace_points[i]
            img.draw_line(
                x1,
                y1,
                x2,
                y2,
                color=COLOR_BLUE,
                thickness=3,
            )
        # 当前循迹点坐标
        current_x, current_y = trace_points[
            self.trace_index
        ]
        # 用蓝色十字标记当前运动位置
        point_size = 6
        img.draw_line(
            current_x - point_size,
            current_y,
            current_x + point_size,
            current_y,
            color=COLOR_BLUE,
            thickness=3,
        )
        img.draw_line(
            current_x,
            current_y - point_size,
            current_x,
            current_y + point_size,
            color=COLOR_BLUE,
            thickness=2,
        )
        # 实时打印当前循迹坐标
        print(
            "循迹坐标 x:%d y:%d 进度:%d/%d"
            % (
                current_x,
                current_y,
                self.trace_index + 1,
                len(trace_points),
            )
        )
        # 当前点显示在图像上
        img.draw_string(
            5,
            30,
            "TRACE X:%d Y:%d"
            % (
                current_x,
                current_y,
            ),
            color=COLOR_BLUE,
            scale=1,
        )
        # 前进到下一个轨迹点
        self.trace_index += self.step_speed
        # 完成一圈后重新开始
        if self.trace_index >= len(trace_points):
            self.trace_index = 0
            print("矩形循迹一圈完成")
        return current_x, current_y
    def reset(self):
        """
        矩形丢失后重新从第一个角点开始。
        """
        self.trace_index = 0
    def _make_trace_points(self, points):
        """
        在矩形四条边上生成连续坐标点。
        """
        trace_points = []
        for edge_index in range(4):
            next_index = (
                edge_index + 1
            ) % 4
            x1 = int(points[edge_index][0])
            y1 = int(points[edge_index][1])

            x2 = int(points[next_index][0])
            y2 = int(points[next_index][1])
            # 在当前边上生成多个插值坐标
            for step in range(self.steps_per_edge):
                ratio = (step/ float(self.steps_per_edge))
                x = int(x1 + (x2 - x1) * ratio)
                y = int(y1 + (y2 - y1) * ratio)
                trace_points.append((x, y))

        # 最后重新回到左上角，闭合矩形
        trace_points.append((int(points[0][0]),int(points[0][1]),))
        return trace_points