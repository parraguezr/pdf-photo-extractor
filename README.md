# PDF Photo Extractor 📸

A multi-signal computer vision tool for automatically extracting, isolating, and cropping individual physical photo prints from scanned album pages in PDF format.

---

## 🌟 The Challenge

When physical photo albums are scanned into PDF files, each page typically contains **1 to 7 individual physical photo prints** arranged arbitrarily on the scanner bed. 

Standard computer vision approaches (such as simple color thresholding or fixed 2x2 grids) fail on real-world album scans due to several complex edge cases:

1. **Aspect Ratio Misclassification**: Standard $4 \times 6$ photo prints have a natural aspect ratio of $1.5$. Naive splitters that assume aspect ratios $>1.4$ indicate "two touching photos" will mistakenly slice single photos in half.
2. **Dark Background Merging**: When photos with dark backgrounds (e.g., dark suits, blue studio backdrops) sit adjacent to each other, simple global thresholding merges them into a single continuous region.
3. **Internal White Objects**: Photos containing white dresses, snow, or light backgrounds can bleed into scanner bed background masks if white pixels are treated purely as scanner glass.
4. **Edge-to-Edge Touching Prints**: Photos placed physically side-by-side or stacked without white borders between them.
5. **Polaroid & White Card Frames**: White paper borders on Polaroids or studio cards get mistaken for scanner background, cutting off the outer white frame.

---

## 🚀 How It Works (Multi-Signal Approach)

`PDF Photo Extractor` solves these challenges through a multi-stage, geometry-first computer vision pipeline:

1. **Native Embedded Raster Stream Extraction**: Reads high-resolution raw scan streams directly from the PDF (e.g. $4800 \times 3200$ pixels) instead of rasterizing at low DPI, preserving maximum archival quality.
2. **Scanner Bed White-Ocean Flood-Fill**: Border-seeded flood-filling isolates the true scanner bed background ("ocean") while protecting internal white elements within photo subjects ("lakes").
3. **Line Segment Detection (LSD)**: Uses OpenCV's Line Segment Detector to identify physical paper print edges (long horizontal and vertical lines).
4. **LAB Color Discontinuity & Seam Scoring**: Evaluates candidate seams using a combined score:
   $$\text{Score} = 1.0 \times \text{Scanner Background} + 0.8 \times \text{Color Discontinuity} + 1.2 \times \text{LSD Straight Lines}$$
5. **Guillotine Seam Partitioning**: Recursively splits page regions only when backed by strong physical seam evidence. Overlapping boxes are impossible **by construction**.
6. **Polaroid Outer Frame Detection**: Detects inner photo content, then inspects surrounding regions for bright, low-saturation rectangular rings to preserve complete outer white card frames.

---

## 📦 Installation

### Prerequisites
- Python 3.9 or higher

### Install Dependencies
```bash
git clone https://github.com/your-username/pdf-photo-extractor.git
cd pdf-photo-extractor
pip install -r requirements.txt
```

---

## 💡 Quick Start

To extract photos from a directory of PDF files:

```bash
python pdf_photo_extractor.py --input /path/to/pdf_folder --output /path/to/output_folder
```

To process a single PDF file:

```bash
python pdf_photo_extractor.py --input /path/to/album_page.pdf --output /path/to/output_folder
```

---

## ⚙️ Command-Line Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input` | `Path` | **Required** | Path to a single PDF file or a folder containing PDF files. |
| `--output` | `Path` | **Required** | Path to the directory where extracted photos and QA previews will be saved. |
| `--detection-long-side` | `int` | `3600` | Working resolution long-side pixel size used for fast detection before mapping back to native high-res coordinates. |
| `--jpeg-quality` | `int` | `95` | JPEG quality (80 to 100) for output extracted photo crops. |

---

## 📁 Output Directory Structure

Running the script creates an organized output directory structured as follows:

```text
output_directory/
├── all_photos/                 # Flat directory containing all extracted photo JPEGs
│   ├── album_page_01_p01.jpg
│   ├── album_page_01_p02.jpg
│   └── ...
├── by_pdf/                     # Subdirectories grouped by source PDF document
│   ├── album_page_01/
│   │   ├── album_page_01_p01.jpg
│   │   └── album_page_01_p02.jpg
│   └── ...
├── qa_previews/                # Visual QA preview images with green bounding boxes
│   ├── album_page_01_qa.jpg
│   └── ...
└── extraction_manifest.json    # Full JSON metadata manifest detailing boxes and file paths
```

---

## 📊 Manifest Metadata Format (`extraction_manifest.json`)

The script generates a full JSON manifest for downstream metadata indexing:

```json
{
  "generated_at": "2026-08-08 15:08:45",
  "total_pdfs_processed": 39,
  "total_extracted_photos": 159,
  "execution_time_seconds": 29.75,
  "results": [
    {
      "pdf_name": "album_page_01.pdf",
      "native_page_size": { "w": 4800, "h": 3200 },
      "photos_extracted_count": 4,
      "photos": [
        {
          "photo_id": "album_page_01_p01",
          "detection_box": { "x": 120, "y": 90, "w": 1650, "h": 1100 },
          "native_box": { "x": 160, "y": 120, "w": 2200, "h": 1466 },
          "file_path": "/path/to/output/by_pdf/album_page_01/album_page_01_p01.jpg",
          "likely_text_card": false
        }
      ],
      "qa_preview_path": "/path/to/output/qa_previews/album_page_01_qa.jpg"
    }
  ]
}
```

---

## 📄 License

This project is open-source software licensed under the [MIT License](LICENSE).
