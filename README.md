# Digital Gauge Reading

This repository contains a computer vision project for automatic digital gauge reading.

The project detects a digital display region, extracts individual seven-segment digits, and recognizes the displayed value using classical computer vision techniques.

## Project Overview

- Detect the digital display region.
- Extract individual digit regions.
- Analyze seven-segment patterns.
- Recognize each digit.
- Output the final digital gauge value.

## Project Structure

```text
digital-gauge-reading
│
├── src
│   └── 01_seven_segment_reading.py
│
├── data
│   └── digital_gauge_sample.jpg
│
├── results
│   ├── 1_original.png
│   ├── 2_black_mask.png
│   ├── 3_black_mask_morph_close.png
│   ├── 4_display_bbox.png
│   ├── 5_digit_rois.png
│   ├── 6_digit_1_roi.png
│   ├── ...
│   └── 9_final_result.png
│
└── docs
    └── presentation.pdf
```

## Processing Pipeline

1. Load the input image
2. Generate a mask for the digital display
3. Apply morphological processing
4. Detect the display region
5. Extract individual digit regions
6. Analyze seven-segment activation patterns
7. Recognize each digit
8. Generate the final reading result

## Sample Results

| Original Image | Display Detection |
|:---:|:---:|
| <img src="./results/1_original.png" width="420"> | <img src="./results/4_display_bbox.png" width="420"> |

| Digit ROIs | Final Result |
|:---:|:---:|
| <img src="./results/5_digit_rois.png" width="420"> | <img src="./results/9_final_result.png" width="420"> |

## Environment

- Python 3.9
- OpenCV
- NumPy

## Notes

- This project was completed as the final project for the Industrial Computer Vision course.
- The digital gauge value is recognized using seven-segment analysis without deep learning.
- The input image is stored in the `data` directory.
- Intermediate processing results are saved in the `results` directory.
