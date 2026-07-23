from maix import image
import cv2
class RectangleDetector:
    def __init__(self):
        # ==================== 检测参数 ====================

        self.min_rect_area = 1000# 矩形轮廓的最小面积
        self.max_rect_area = 0# 矩形轮廓的最大面积
        self.blur_size = 5# 高斯滤波核大小，必须是大于0的奇数
        self.binary_block_size = 31# 自适应二值化邻域大小，必须是大于1的奇数
        self.binary_c = 7# 自适应二值化常数
        self.canny_low = 50# Canny边缘检测低阈值
        self.canny_high = 150# Canny边缘检测高阈值
        self.close_kernel_size = 3# 闭运算核大小
        self.approx_epsilon_ratio = 0.02# 多边形逼近系数
        self.min_width = 20# 最小宽度
        self.min_height = 20# 最小高度
        self.min_aspect_ratio = 0.4# 最小宽高比
        self.max_aspect_ratio = 2.5# 最大宽高比
        self.min_fill_ratio = 0.35# 轮廓面积占外接矩形面积最低比例

        # ==================== ROI参数 ====================
        self.roi = None# 当前ROI，None表示全图识别
        self.roi_margin = 30# 矩形四周扩大范围
    def find(self, img):
        # MaixPy图像转换为OpenCV图像
        full_cv = image.image2cv(
            img,
            False,
            False,
        )
        # ==================== ROI裁剪 ====================
        roi_x = 0
        roi_y = 0
        using_roi = False
        if self.roi is not None:
            roi_x, roi_y, roi_w, roi_h = self.roi

            roi_x = max(0, int(roi_x))
            roi_y = max(0, int(roi_y))
            roi_w = min(int(roi_w), img.width() - roi_x)
            roi_h = min(int(roi_h), img.height() - roi_y)

            if roi_w > 10 and roi_h > 10:
                img_cv = full_cv[
                    roi_y:roi_y + roi_h,
                    roi_x:roi_x + roi_w
                ]
                using_roi = True
            else:
                self.roi = None
                roi_x = 0
                roi_y = 0
                img_cv = full_cv
        else:
            img_cv = full_cv
        # ==================== 第一步：灰度化 ====================
        gray = cv2.cvtColor(
            img_cv,
            cv2.COLOR_RGB2GRAY,
        )
        # ==================== 第二步：高斯滤波 ====================
        blur_size = self._make_odd(
            self.blur_size,
            3,
        )
        blurred = cv2.GaussianBlur(
            gray,
            (blur_size, blur_size),
            0,
        )
        # ==================== 第三步：自适应二值化 ====================
        block_size = self._make_odd(
            self.binary_block_size,
            3,
        )
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            self.binary_c,
        )
        # ==================== 第四步：闭运算 ====================
        kernel_size = max(
            1,
            int(self.close_kernel_size),
        )
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_size, kernel_size),
        )
        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )
        # ==================== 第五步：Canny边缘检测 ====================
        edges = cv2.Canny(
            closed,
            self.canny_low,
            self.canny_high,
        )
        # ==================== 第六步：查找轮廓 ====================
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        best_result = None
        best_area = 0

        # ==================== 第七步：四边形筛选 ====================
        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.min_rect_area:
                continue

            if (
                self.max_rect_area > 0
                and area > self.max_rect_area
            ):
                continue

            perimeter = cv2.arcLength(
                contour,
                True,
            )

            if perimeter <= 0:
                continue

            approx = cv2.approxPolyDP(
                contour,
                self.approx_epsilon_ratio * perimeter,
                True,
            )

            if len(approx) != 4:
                continue

            if not cv2.isContourConvex(approx):
                continue

            x, y, w, h = cv2.boundingRect(approx)

            if w < self.min_width:
                continue

            if h < self.min_height:
                continue

            aspect_ratio = w / float(h)

            if aspect_ratio < self.min_aspect_ratio:
                continue

            if aspect_ratio > self.max_aspect_ratio:
                continue

            bounding_area = w * h

            if bounding_area <= 0:
                continue

            fill_ratio = area / float(bounding_area)

            if fill_ratio < self.min_fill_ratio:
                continue

            # ROI坐标转换为完整画面坐标
            points = approx.reshape(4, 2).copy()
            points[:, 0] += roi_x
            points[:, 1] += roi_y
            points = self._order_points(points)

            target_x = int(
                points[:, 0].mean()
            )
            target_y = int(
                points[:, 1].mean()
            )
            center_x = img.width() // 2
            center_y = img.height() // 2

            full_x = x + roi_x
            full_y = y + roi_y

            dx = target_x - center_x
            dy = target_y - center_y

            if area > best_area:
                best_area = area

                best_result = {
                    "found": True,
                    "points": points,
                    "x": full_x,
                    "y": full_y,
                    "w": w,
                    "h": h,
                    "target_x": target_x,
                    "target_y": target_y,
                    "center_x": center_x,
                    "center_y": center_y,
                    "dx": dx,
                    "dy": dy,
                    "area": int(area),
                    "aspect_ratio": aspect_ratio,
                    "fill_ratio": fill_ratio,
                    "stable_frames": 1,
                    "roi_margin": self.roi_margin,
                    "using_roi": using_roi,
                    "gray": gray,
                    "binary": binary,
                    "closed": closed,
                    "edges": edges,
                }

        # 找到了有效矩形
        if best_result is not None:
            self.roi = self._build_roi(
                best_result,
                img.width(),
                img.height(),
            )
            best_result["roi"] = self.roi
            return best_result

        # ROI内没有找到矩形，下一帧恢复全图识别
        self.roi = None

        return {
            "found": False,
            "reject_reason": "no_rectangle",
            "stable_frames": 0,
            "roi_margin": 0,
            "using_roi": using_roi,
            "gray": gray,
            "binary": binary,
            "closed": closed,
            "edges": edges,
        }

    def _build_roi(
        self,
        result,
        img_width,
        img_height,
    ):
        # 在当前矩形四周扩大范围，建立下一帧ROI
        margin = self.roi_margin

        roi_x = max(0,result["x"] - margin,)
        roi_y = max(0,result["y"] - margin,)
        roi_right = min(img_width,result["x"] + result["w"] + margin,)
        roi_bottom = min(img_height,result["y"] + result["h"] + margin,)
        roi_w = roi_right - roi_x
        roi_h = roi_bottom - roi_y
        return (
            int(roi_x),
            int(roi_y),
            int(roi_w),
            int(roi_h),
        )

    def _order_points(self, points):
        ordered = points.copy()
        coordinate_sum = ( points[:, 0] + points[:, 1])
        coordinate_diff = ( points[:, 0] - points[:, 1])
        ordered[0] = points[coordinate_sum.argmin()]
        ordered[1] = points[coordinate_diff.argmax()]
        ordered[2] = points[coordinate_sum.argmax()]
        ordered[3] = points[coordinate_diff.argmin()]
        return ordered

    def _make_odd(self, value, minimum):
        value = max(
            int(value),
            int(minimum),
        )

        if value % 2 == 0:
            value += 1

        return value

    def reset_roi(self):
        # 手动清除ROI，下一帧重新进行全图识别
        self.roi = None
