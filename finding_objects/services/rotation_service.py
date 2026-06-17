from __future__ import annotations

import math

from finding_objects.services.image_service import import_cv2


class RotationService:
    def __init__(self) -> None:
        self.cv2 = import_cv2()

    def estimate_orientation_degrees(self, image) -> float:
        contour = self._extract_primary_contour(image)
        if contour is None or len(contour) < 5:
            return 90.0 if image.shape[0] >= image.shape[1] else 0.0

        points = contour.reshape(-1, 2).astype("float32")
        _, eigenvectors = self.cv2.PCACompute(points, mean=None)
        major_axis = eigenvectors[0]
        angle = math.degrees(math.atan2(float(major_axis[1]), float(major_axis[0])))

        while angle > 90:
            angle -= 180
        while angle <= -90:
            angle += 180

        return angle

    def rotate_to_vertical(self, image):
        orientation = self.estimate_orientation_degrees(image)
        rotation_angle = 90 - orientation

        while rotation_angle > 90:
            rotation_angle -= 180
        while rotation_angle <= -90:
            rotation_angle += 180

        rotated = self._rotate_bound(image, rotation_angle)
        trimmed = self._trim_to_content(rotated)

        if trimmed.shape[1] > trimmed.shape[0]:
            trimmed = self.cv2.rotate(trimmed, self.cv2.ROTATE_90_CLOCKWISE)

        return trimmed, orientation

    def _extract_primary_contour(self, image):
        gray = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2GRAY)
        blurred = self.cv2.GaussianBlur(gray, (5, 5), 0)
        kernel = self.cv2.getStructuringElement(self.cv2.MORPH_RECT, (5, 5))
        min_area = image.shape[0] * image.shape[1] * 0.02

        _, threshold = self.cv2.threshold(
            blurred,
            0,
            255,
            self.cv2.THRESH_BINARY_INV + self.cv2.THRESH_OTSU,
        )
        threshold = self.cv2.morphologyEx(
            threshold,
            self.cv2.MORPH_CLOSE,
            kernel,
            iterations=2,
        )
        threshold_contours, _ = self.cv2.findContours(
            threshold,
            self.cv2.RETR_EXTERNAL,
            self.cv2.CHAIN_APPROX_SIMPLE,
        )
        filtered_threshold = [
            contour
            for contour in threshold_contours
            if self.cv2.contourArea(contour) >= min_area
        ]
        if filtered_threshold:
            return max(filtered_threshold, key=self.cv2.contourArea)

        edges = self.cv2.Canny(blurred, 50, 150)
        closed = self.cv2.morphologyEx(edges, self.cv2.MORPH_CLOSE, kernel, iterations=2)
        edge_contours, _ = self.cv2.findContours(
            closed,
            self.cv2.RETR_EXTERNAL,
            self.cv2.CHAIN_APPROX_SIMPLE,
        )
        filtered_edges = [
            contour for contour in edge_contours if self.cv2.contourArea(contour) >= min_area
        ]
        if filtered_edges:
            return max(filtered_edges, key=self.cv2.contourArea)

        if edge_contours:
            return max(edge_contours, key=self.cv2.contourArea)

        if threshold_contours:
            return max(threshold_contours, key=self.cv2.contourArea)

        return None

    def _rotate_bound(self, image, angle: float):
        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = self.cv2.getRotationMatrix2D(center, angle, 1.0)

        cos_value = abs(matrix[0, 0])
        sin_value = abs(matrix[0, 1])
        new_width = int((height * sin_value) + (width * cos_value))
        new_height = int((height * cos_value) + (width * sin_value))

        matrix[0, 2] += (new_width / 2.0) - center[0]
        matrix[1, 2] += (new_height / 2.0) - center[1]

        return self.cv2.warpAffine(
            image,
            matrix,
            (new_width, new_height),
            flags=self.cv2.INTER_CUBIC,
            borderMode=self.cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def _trim_to_content(self, image):
        contour = self._extract_primary_contour(image)
        if contour is not None:
            x, y, w, h = self.cv2.boundingRect(contour)
            padding = 8
            left = max(0, x - padding)
            top = max(0, y - padding)
            right = min(image.shape[1], x + w + padding)
            bottom = min(image.shape[0], y + h + padding)
            return image[top:bottom, left:right]

        gray = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2GRAY)
        _, threshold = self.cv2.threshold(gray, 3, 255, self.cv2.THRESH_BINARY)
        points = self.cv2.findNonZero(threshold)
        if points is None:
            return image

        x, y, w, h = self.cv2.boundingRect(points)
        return image[y : y + h, x : x + w]
