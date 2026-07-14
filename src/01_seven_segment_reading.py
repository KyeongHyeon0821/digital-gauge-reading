# 01_seven_segment_reading.py
# 산업컴퓨터비전실제 기말 프로젝트
# 7-Segment 디지털 게이지 인식
# 이미지 입력 → 베젤 검출 → 숫자 ROI 분할 → 7세그먼트 ON/OFF 판별 → 결과 저장

from pathlib import Path

import cv2
import numpy as np


# =========================
# 1. 사용자 설정
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "data" / "digital_gauge_sample.jpg"
SAVE_DIR = BASE_DIR / "results"

# 검은 디스플레이 베젤 검출 파라미터
V_MAX = 55
MIN_AREA = 1000

# 디스플레이 박스 기준 숫자 4자리 ROI 정규화 좌표
DIGIT_BOXES_NORM = [
    (0.02, 0.10, 0.25, 0.90),  # Digit 1
    (0.26, 0.10, 0.49, 0.90),  # Digit 2
    (0.50, 0.10, 0.73, 0.90),  # Digit 3
    (0.74, 0.10, 0.98, 0.90),  # Digit 4
]

# 숫자 밝기 이진화 파라미터
BRIGHT_THRESH = 130
MORPH_KERNEL_SIZE = (3, 5)

# 세그먼트 ON/OFF 판정 임계값
SEG_THRESH = 0.45
MID_SEG_THRESH = 0.50
BOTTOM_SEG_THRESH = 0.27

# 7세그먼트 ON/OFF 패턴 → 숫자
# 순서: [top, top-left, top-right, middle, bottom-left, bottom-right, bottom]
DIGITS_LOOKUP = {
    (1, 1, 1, 0, 1, 1, 1): 0,
    (0, 0, 1, 0, 0, 1, 0): 1,
    (1, 0, 1, 1, 1, 0, 1): 2,
    (1, 0, 1, 1, 0, 1, 1): 3,
    (0, 1, 1, 1, 0, 1, 0): 4,
    (1, 1, 0, 1, 0, 1, 1): 5,
    (1, 1, 0, 1, 1, 1, 1): 6,
    (1, 1, 1, 0, 0, 1, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
    (1, 1, 1, 1, 0, 1, 0): 9,  # 숫자 9의 다른 형태
}


# =========================
# 2. 공통 함수
# =========================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clip(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def save_image(name: str, image: np.ndarray) -> None:
    ensure_dir(SAVE_DIR)
    save_path = SAVE_DIR / name

    if not cv2.imwrite(str(save_path), image):
        raise IOError(f"이미지 저장에 실패했습니다: {save_path}")


# =========================
# 3. 디스플레이 베젤 자동 검출
# =========================

def detect_display_bbox(image_bgr: np.ndarray):
    """
    HSV 색공간에서 어두운 영역을 마스크로 만든 후,
    가장 큰 contour를 디스플레이 베젤 영역으로 선택한다.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_black = np.array([0, 0, 0], dtype=np.uint8)
    upper_black = np.array([180, 255, V_MAX], dtype=np.uint8)
    black_mask = cv2.inRange(hsv, lower_black, upper_black)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    black_mask_closed = cv2.morphologyEx(
        black_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    contours, _ = cv2.findContours(
        black_mask_closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= MIN_AREA
    ]

    if not valid_contours:
        return None, black_mask, black_mask_closed

    display_contour = max(valid_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(display_contour)

    return (x, y, w, h), black_mask, black_mask_closed


def draw_display_bbox(image_bgr: np.ndarray, bbox):
    out = image_bgr.copy()

    if bbox is None:
        cv2.putText(
            out,
            "DISPLAY NOT FOUND",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )
        return out

    x, y, w, h = bbox
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return out


# =========================
# 4. 숫자 ROI 분할
# =========================

def build_digit_rois_from_bbox(image_bgr: np.ndarray, bbox):
    """
    검출된 디스플레이 박스를 기준으로
    4개의 숫자 영역을 비율로 분할한다.
    """
    image_height, image_width = image_bgr.shape[:2]
    x, y, w, h = bbox
    rois = []

    for index, (nx0, ny0, nx1, ny1) in enumerate(
        DIGIT_BOXES_NORM,
        start=1,
    ):
        x1 = int(x + nx0 * w)
        y1 = int(y + ny0 * h)
        x2 = int(x + nx1 * w)
        y2 = int(y + ny1 * h)

        x1 = clip(x1, 0, image_width - 1)
        y1 = clip(y1, 0, image_height - 1)
        x2 = clip(x2, 0, image_width)
        y2 = clip(y2, 0, image_height)

        if x2 <= x1 or y2 <= y1:
            continue

        rois.append(
            {
                "index": index,
                "box": (x1, y1, x2 - x1, y2 - y1),
                "image": image_bgr[y1:y2, x1:x2].copy(),
            }
        )

    return rois


def draw_digit_rois(image_bgr: np.ndarray, digit_rois):
    out = image_bgr.copy()

    for roi in digit_rois:
        x, y, w, h = roi["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), 2)

    return out


# =========================
# 5. 7세그먼트 숫자 인식
# =========================

def make_bright_mask(roi_bgr: np.ndarray):
    """숫자 LED처럼 밝은 부분만 추출한다."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    _, bright_mask = cv2.threshold(
        gray,
        BRIGHT_THRESH,
        255,
        cv2.THRESH_BINARY,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        MORPH_KERNEL_SIZE,
    )

    bright_mask = cv2.morphologyEx(
        bright_mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    return gray, bright_mask


def recognize_single_digit(roi_bgr: np.ndarray):
    """
    1. 숫자 ROI에서 밝은 LED 영역 추출
    2. 밝은 contour의 boundingRect를 실제 숫자 영역으로 사용
    3. 숫자 영역을 7개 세그먼트로 나누어 ON/OFF 판단
    """
    gray, bright_mask = make_bright_mask(roi_bgr)

    contours, _ = cv2.findContours(
        bright_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    digit_contours = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w >= 4 and h >= 15:
            digit_contours.append(contour)

    if not digit_contours:
        empty_vis = cv2.cvtColor(bright_mask, cv2.COLOR_GRAY2BGR)
        return "?", [0] * 7, [0.0] * 7, gray, bright_mask, empty_vis

    digit_contour = max(digit_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(digit_contour)

    # 좁은 숫자 1 보정
    if w < 15:
        x = max(0, x - (w * 2))
        w *= 3

    x2 = min(x + w, bright_mask.shape[1])
    y2 = min(y + h, bright_mask.shape[0])
    digit_mask = bright_mask[y:y2, x:x2]

    roi_height, roi_width = digit_mask.shape

    if roi_height == 0 or roi_width == 0:
        empty_vis = cv2.cvtColor(bright_mask, cv2.COLOR_GRAY2BGR)
        return "?", [0] * 7, [0.0] * 7, gray, bright_mask, empty_vis

    segment_width = int(roi_width * 0.30)
    segment_height = int(roi_height * 0.18)
    middle_half_height = int(roi_height * 0.05)

    segments = [
        ((0, 0), (roi_width, segment_height)),
        ((0, 0), (segment_width, roi_height // 2)),
        ((roi_width - segment_width, 0), (roi_width, roi_height // 2)),
        (
            (0, (roi_height // 2) - middle_half_height),
            (roi_width, (roi_height // 2) + middle_half_height),
        ),
        ((0, roi_height // 2), (segment_width, roi_height)),
        (
            (roi_width - segment_width, roi_height // 2),
            (roi_width, roi_height),
        ),
        ((0, roi_height - segment_height), (roi_width, roi_height)),
    ]

    on_pattern = [0] * 7
    ratios = [0.0] * 7
    segment_vis = cv2.cvtColor(digit_mask, cv2.COLOR_GRAY2BGR)

    for index, ((x1, y1), (x2, y2)) in enumerate(segments):
        segment_roi = digit_mask[y1:y2, x1:x2]
        nonzero_count = cv2.countNonZero(segment_roi)
        segment_area = max(1, (x2 - x1) * (y2 - y1))
        ratio = nonzero_count / float(segment_area)
        ratios[index] = ratio

        if index == 3:
            threshold = MID_SEG_THRESH
        elif index == 6:
            threshold = BOTTOM_SEG_THRESH
        else:
            threshold = SEG_THRESH

        if ratio > threshold:
            on_pattern[index] = 1

        color = (0, 255, 0) if on_pattern[index] else (0, 0, 255)
        cv2.rectangle(segment_vis, (x1, y1), (x2, y2), color, 1)

    digit = DIGITS_LOOKUP.get(tuple(on_pattern), "?")

    return digit, on_pattern, ratios, gray, bright_mask, segment_vis


def recognize_all_digits(image_bgr: np.ndarray, digit_rois):
    output = image_bgr.copy()
    result_digits = []

    for roi in digit_rois:
        index = roi["index"]
        x, y, w, h = roi["box"]
        roi_image = roi["image"]

        (
            digit,
            on_pattern,
            ratios,
            _,
            bright_mask,
            segment_vis,
        ) = recognize_single_digit(roi_image)

        result_digits.append(str(digit))

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            output,
            str(digit),
            (x + 5, max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        save_image(f"6_digit_{index}_roi.png", roi_image)
        save_image(f"7_digit_{index}_bright_mask.png", bright_mask)
        save_image(f"8_digit_{index}_segment_onoff.png", segment_vis)

        ratio_text = ", ".join(f"{ratio:.2f}" for ratio in ratios)
        print(
            f"D{index}: ratio=[{ratio_text}] "
            f"pattern={on_pattern} -> digit={digit}"
        )

    final_value = "".join(result_digits)

    return output, final_value


# =========================
# 6. 메인 실행
# =========================

def main() -> None:
    ensure_dir(SAVE_DIR)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(
            f"이미지를 불러올 수 없습니다: {IMAGE_PATH}"
        )

    save_image("1_original.png", image)

    bbox, black_mask, black_mask_closed = detect_display_bbox(image)

    save_image("2_black_mask.png", black_mask)
    save_image("3_black_mask_morph_close.png", black_mask_closed)

    display_vis = draw_display_bbox(image, bbox)
    save_image("4_display_bbox.png", display_vis)

    if bbox is None:
        print("디스플레이 베젤 영역을 찾지 못했습니다.")
        return

    digit_rois = build_digit_rois_from_bbox(image, bbox)

    if len(digit_rois) != 4:
        print(f"경고: 숫자 ROI가 {len(digit_rois)}개 생성되었습니다.")

    roi_vis = draw_digit_rois(display_vis, digit_rois)
    save_image("5_digit_rois.png", roi_vis)

    final_image, final_value = recognize_all_digits(image, digit_rois)
    save_image("9_final_result.png", final_image)

    print(f"Final recognized value: {final_value}")
    print(f"Results saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()