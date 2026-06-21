"""Registry of all datasets to fetch for the industrial-vision-datasets repo.

Each entry is a plain dict consumed by download_all.py / generate_metadata.py.
`source_type` selects which handler in download_all.py processes the entry:
    kaggle | huggingface | roboflow | website
"""

SOURCES = [
    # ---------------- RUST ----------------
    {
        "id": "rust_iron_dataset",
        "name": "Rust Iron Dataset",
        "category": "rust",
        "source_type": "kaggle",
        "source_url": "https://www.kaggle.com/datasets/benpepperpots/rust-iron-dataset",
        "kaggle_slug": "benpepperpots/rust-iron-dataset",
        "dest_dir": "rust/rust_iron_dataset",
    },
    {
        "id": "rust_yolo12_version",
        "name": "Rust YOLO12 Version",
        "category": "rust",
        "source_type": "kaggle",
        "source_url": "https://www.kaggle.com/datasets/mrifatrashid/rust-yolo12-version",
        "kaggle_slug": "mrifatrashid/rust-yolo12-version",
        "dest_dir": "rust/rust_yolo12_version",
    },
    {
        "id": "roboflow_rust_search",
        "name": "Roboflow Universe - rust search",
        "category": "rust",
        "source_type": "roboflow",
        "source_url": "https://universe.roboflow.com/search?q=rust",
        "dest_dir": "rust/roboflow_rust",
    },
    # ---------------- CORROSION ----------------
    {
        "id": "corrosion_detect_dataset",
        "name": "Corrosion Detect Dataset",
        "category": "corrosion",
        "source_type": "kaggle",
        "source_url": "https://www.kaggle.com/datasets/wednesday233/corrosion-detect-dataset",
        "kaggle_slug": "wednesday233/corrosion-detect-dataset",
        "dest_dir": "corrosion/corrosion_detect_dataset",
    },
    {
        "id": "corrosion_detection",
        "name": "Corrosion Detection",
        "category": "corrosion",
        "source_type": "kaggle",
        "source_url": "https://www.kaggle.com/datasets/bsurya27/corrosion-detection",
        "kaggle_slug": "bsurya27/corrosion-detection",
        "dest_dir": "corrosion/corrosion_detection",
    },
    {
        "id": "corrosion_bi3q3",
        "name": "LibreYOLO Corrosion (bi3q3)",
        "category": "corrosion",
        "source_type": "huggingface",
        "source_url": "https://huggingface.co/datasets/LibreYOLO/corrosion-bi3q3",
        "hf_repo": "LibreYOLO/corrosion-bi3q3",
        "dest_dir": "corrosion/corrosion_bi3q3",
    },
    # ---------------- UNDERWATER ENHANCEMENT ----------------
    {
        "id": "lsui_dataset",
        "name": "LSUI - Large Scale Underwater Image Dataset",
        "category": "underwater_enhancement",
        "source_type": "kaggle",
        "source_url": "https://www.kaggle.com/datasets/noureldin199/lsui-large-scale-underwater-image-dataset",
        "kaggle_slug": "noureldin199/lsui-large-scale-underwater-image-dataset",
        "dest_dir": "underwater_enhancement/lsui_dataset",
    },
    {
        "id": "euvp_dataset",
        "name": "EUVP Dataset",
        "category": "underwater_enhancement",
        "source_type": "website",
        "source_url": "https://irvlab.cs.umn.edu/resources/euvp-dataset",
        "dest_dir": "underwater_enhancement/euvp_dataset",
    },
    {
        "id": "uieb_dataset",
        "name": "UIEB Benchmark Dataset",
        "category": "underwater_enhancement",
        "source_type": "website",
        "source_url": "https://li-chongyi.github.io/proj_benchmark.html",
        "dest_dir": "underwater_enhancement/uieb_dataset",
    },
]
