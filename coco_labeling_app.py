# bir klasördeki resimleri coco formatında etiketleme hizmeti sağlar.

from __future__ import annotations

import json
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Any

import cv2
import numpy as np


IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
COCO_FILENAME = "annotations.json"
DEFAULT_CATEGORY_NAME = "plate"
DARKNESS_THRESHOLD = 72.0
MIN_BOX_SIZE = 4.0

COLORS = {
    "background": "#0b1120",
    "surface": "#111827",
    "surface_light": "#1f2937",
    "border": "#334155",
    "text": "#f8fafc",
    "muted": "#94a3b8",
    "accent": "#38bdf8",
    "accent_dark": "#075985",
    "success": "#4ade80",
    "warning": "#fbbf24",
    "error": "#fb7185",
}

CocoDataset = dict[str, Any]


@dataclass(frozen=True)
class BoxAnnotation:
    category_id: int
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class DisplayTransform:
    scale: float
    offset_x: float
    offset_y: float


def scan_images(folder: Path) -> list[Path]:
    """Return supported image files in *folder*, sorted by display name."""

    if not folder.exists():
        raise FileNotFoundError(f"Klasör bulunamadı: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Klasör değil: {folder}")

    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def create_empty_coco_dataset() -> CocoDataset:
    """Create a minimal COCO detection document with the default class."""

    return {
        "info": {
            "description": "COCO detection annotations created with Image Labeler",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": DEFAULT_CATEGORY_NAME,
                "supercategory": "object",
            }
        ],
    }


def _record_id(record: dict[str, Any]) -> int:
    try:
        return int(record.get("id", 0))
    except (TypeError, ValueError):
        return 0


def _next_id(records: list[dict[str, Any]]) -> int:
    return max((_record_id(record) for record in records), default=0) + 1


def load_coco_dataset(path: Path) -> CocoDataset:
    """Load a COCO document or return a new project when it does not exist."""

    if not path.exists():
        return create_empty_coco_dataset()

    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"COCO dosyası okunamadı: {error}") from error

    if not isinstance(dataset, dict):
        raise ValueError("COCO dosyasının kökü bir JSON nesnesi olmalı.")

    for key in ("images", "annotations", "categories"):
        value = dataset.setdefault(key, [])
        if not isinstance(value, list):
            raise ValueError(f"COCO alanı liste değil: {key}")

    info = dataset.setdefault("info", {})
    if not isinstance(info, dict):
        dataset["info"] = {}

    if not dataset["categories"]:
        dataset["categories"].append(
            {
                "id": 1,
                "name": DEFAULT_CATEGORY_NAME,
                "supercategory": "object",
            }
        )

    return dataset


def save_coco_dataset(path: Path, dataset: CocoDataset) -> None:
    """Write a COCO document atomically so an interrupted save leaves the old file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")

    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(dataset, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary_path.replace(path)
    except (OSError, TypeError, ValueError):
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def sorted_categories(dataset: CocoDataset) -> list[dict[str, Any]]:
    """Return valid categories in stable ID order."""

    categories = [
        category
        for category in dataset.get("categories", [])
        if isinstance(category, dict)
    ]
    return sorted(categories, key=_record_id)


def add_category(dataset: CocoDataset, name: str) -> int:
    """Add a category, or return the existing ID for a case-insensitive duplicate."""

    normalized_name = " ".join(name.strip().split())
    if not normalized_name:
        raise ValueError("Sınıf adı boş olamaz.")

    categories = dataset.setdefault("categories", [])
    for category in categories:
        if str(category.get("name", "")).casefold() == normalized_name.casefold():
            return _record_id(category)

    category_id = _next_id(categories)
    categories.append(
        {
            "id": category_id,
            "name": normalized_name,
            "supercategory": "object",
        }
    )
    return category_id


def category_name(dataset: CocoDataset, category_id: int) -> str:
    for category in sorted_categories(dataset):
        if _record_id(category) == category_id:
            return str(category.get("name", f"category-{category_id}"))
    return f"category-{category_id}"


def register_image(
    dataset: CocoDataset,
    file_name: str,
    width: int,
    height: int,
) -> int:
    """Insert or update an image record and return its stable COCO ID."""

    images = dataset.setdefault("images", [])
    normalized_name = str(file_name)
    for image in images:
        if str(image.get("file_name", "")) == normalized_name:
            image["width"] = int(width)
            image["height"] = int(height)
            return _record_id(image)

    image_id = _next_id(images)
    images.append(
        {
            "id": image_id,
            "file_name": normalized_name,
            "width": int(width),
            "height": int(height),
        }
    )
    return image_id


def register_image_files(dataset: CocoDataset, image_paths: list[Path]) -> int:
    """Register readable files so an explicit full save contains all folder images."""

    registered_count = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        height, width = image.shape[:2]
        register_image(dataset, image_path.name, width, height)
        registered_count += 1
    return registered_count


def annotations_for_image(
    dataset: CocoDataset,
    file_name: str,
) -> list[BoxAnnotation]:
    """Read valid bounding boxes belonging to a COCO image record."""

    image_id = next(
        (
            _record_id(image)
            for image in dataset.get("images", [])
            if str(image.get("file_name", "")) == str(file_name)
        ),
        None,
    )
    if image_id is None:
        return []

    result: list[BoxAnnotation] = []
    for annotation in dataset.get("annotations", []):
        if not isinstance(annotation, dict):
            continue
        if _record_id({"id": annotation.get("image_id")}) != image_id:
            continue

        raw_bbox = annotation.get("bbox")
        if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
            continue
        try:
            bbox = tuple(float(value) for value in raw_bbox)
            category_id = int(annotation["category_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        result.append(BoxAnnotation(category_id=category_id, bbox=bbox))

    return result


def replace_image_annotations(
    dataset: CocoDataset,
    image_id: int,
    boxes: list[BoxAnnotation],
) -> None:
    """Replace one image's boxes while preserving annotations for other images."""

    annotations = [
        annotation
        for annotation in dataset.setdefault("annotations", [])
        if _record_id({"id": annotation.get("image_id")}) != image_id
    ]

    next_annotation_id = _next_id(annotations)
    for box in boxes:
        x, y, width, height = (round(float(value), 2) for value in box.bbox)
        if width <= 0 or height <= 0:
            continue
        annotations.append(
            {
                "id": next_annotation_id,
                "image_id": int(image_id),
                "category_id": int(box.category_id),
                "segmentation": [],
                "area": round(width * height, 2),
                "bbox": [x, y, width, height],
                "iscrowd": 0,
            }
        )
        next_annotation_id += 1

    dataset["annotations"] = annotations


def normalize_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    """Clamp two image points and return a COCO ``[x, y, width, height]`` box."""

    if image_width <= 0 or image_height <= 0:
        return None

    left = max(0.0, min(float(image_width), min(float(x1), float(x2))))
    top = max(0.0, min(float(image_height), min(float(y1), float(y2))))
    right = max(0.0, min(float(image_width), max(float(x1), float(x2))))
    bottom = max(0.0, min(float(image_height), max(float(y1), float(y2))))
    width = right - left
    height = bottom - top

    if width < MIN_BOX_SIZE or height < MIN_BOX_SIZE:
        return None
    return (round(left, 2), round(top, 2), round(width, 2), round(height, 2))


def fit_image_transform(
    image_width: int,
    image_height: int,
    canvas_width: int,
    canvas_height: int,
    padding: int = 20,
) -> DisplayTransform:
    if image_width <= 0 or image_height <= 0:
        return DisplayTransform(scale=1.0, offset_x=0.0, offset_y=0.0)

    available_width = max(canvas_width - 2 * padding, 1)
    available_height = max(canvas_height - 2 * padding, 1)
    scale = min(available_width / image_width, available_height / image_height)
    rendered_width = image_width * scale
    rendered_height = image_height * scale
    return DisplayTransform(
        scale=scale,
        offset_x=(canvas_width - rendered_width) / 2,
        offset_y=(canvas_height - rendered_height) / 2,
    )


def image_to_canvas_point(
    point: tuple[float, float],
    transform: DisplayTransform,
) -> tuple[float, float]:
    return (
        point[0] * transform.scale + transform.offset_x,
        point[1] * transform.scale + transform.offset_y,
    )


def canvas_to_image_point(
    point: tuple[float, float],
    transform: DisplayTransform,
) -> tuple[float, float]:
    return (
        (point[0] - transform.offset_x) / transform.scale,
        (point[1] - transform.offset_y) / transform.scale,
    )


def mean_luminance(image: np.ndarray) -> float:
    if image.size == 0:
        raise ValueError("Boş görüntü için parlaklık hesaplanamaz.")
    if image.ndim == 2:
        grayscale = image
    elif image.ndim == 3 and image.shape[2] == 4:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] >= 3:
        grayscale = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Desteklenmeyen görüntü şekli.")
    return float(np.mean(grayscale))


def is_dark_image(image: np.ndarray, threshold: float = DARKNESS_THRESHOLD) -> bool:
    return mean_luminance(image) < threshold


def enhance_dark_image(image: np.ndarray) -> np.ndarray:
    """Brighten a dark BGR preview without mutating the source array."""

    if image.ndim != 3 or image.shape[2] < 3:
        return image.copy()
    if not is_dark_image(image):
        return image.copy()

    result = image[:, :, :3].copy()
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    result = cv2.cvtColor(
        cv2.merge((lightness, channel_a, channel_b)),
        cv2.COLOR_LAB2BGR,
    )

    gamma = 0.72
    lookup_table = np.array(
        [((value / 255.0) ** gamma) * 255 for value in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(result, lookup_table)


def prepare_display_image(image: np.ndarray, lighting_enabled: bool) -> np.ndarray:
    if lighting_enabled and is_dark_image(image):
        return enhance_dark_image(image)
    return image.copy()


class CocoLabelingApp:
    """Dark-mode COCO bounding-box labeling application."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("COCO Image Labeler")
        self.root.geometry("1280x820")
        self.root.minsize(980, 650)
        self.root.configure(bg=COLORS["background"])

        self.folder: Path | None = None
        self.output_file: Path | None = None
        self.image_paths: list[Path] = []
        self.current_index = 0
        self.current_image: np.ndarray | None = None
        self.current_photo: tk.PhotoImage | None = None
        self.current_annotations: list[BoxAnnotation] = []
        self.dataset: CocoDataset = create_empty_coco_dataset()
        self.display_transform: DisplayTransform | None = None
        self.selected_annotation_index: int | None = None
        self.drag_start_image: tuple[float, float] | None = None
        self.drag_current_image: tuple[float, float] | None = None
        self.cursor_image_point: tuple[float, float] | None = None
        self.cursor_guide_ids: tuple[int, int, int] | None = None
        self.active_category_id: int | None = None
        self.category_ids: list[int] = []

        self.folder_var = tk.StringVar(value="Henüz klasör seçilmedi")
        self.file_var = tk.StringVar(value="Bir klasör seçerek başlayın")
        self.counter_var = tk.StringVar(value="0 / 0")
        self.annotation_count_var = tk.StringVar(value="0 kutu")
        self.status_var = tk.StringVar(
            value="Klasör açın; boş alanda sürükleyerek kutu çizin."
        )
        self.lighting_status_var = tk.StringVar(value="Aydınlatma bekleniyor")
        self.lighting_enabled = tk.BooleanVar(value=True)

        self.preview_canvas: tk.Canvas
        self.class_entry: tk.Entry
        self.class_listbox: tk.Listbox
        self.annotation_listbox: tk.Listbox

        self._build_ui()
        self._populate_categories()
        self.root.bind_all("<Left>", self._on_previous)
        self.root.bind_all("<Right>", self._on_next)
        self.root.bind_all("<Delete>", self._on_delete_key)
        self.root.bind_all("<Control-s>", self._on_save_shortcut)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        header = tk.Frame(self.root, bg=COLORS["background"])
        header.grid(row=0, column=0, sticky="ew", padx=26, pady=(22, 14))
        header.grid_columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="COCO IMAGE LABELER",
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=("Segoe UI", 20, "bold"),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="Detection kutularını çiz, sınıf ata ve COCO formatında kaydet",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 10),
        ).grid(row=1, column=0, sticky="w", pady=(3, 0))

        self._create_button(
            header,
            "KLASÖR AÇ",
            self.choose_folder,
            accent=True,
        ).grid(row=0, column=1, rowspan=2, padx=(12, 8), sticky="e")
        self._create_button(
            header,
            "COCO KAYDET",
            self._on_save_project,
        ).grid(row=0, column=2, rowspan=2, sticky="e")

        workspace = tk.Frame(self.root, bg=COLORS["background"])
        workspace.grid(row=1, column=0, sticky="nsew", padx=26)
        workspace.grid_rowconfigure(0, weight=1)
        workspace.grid_columnconfigure(1, weight=1)

        left_panel = self._create_panel(workspace)
        left_panel.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        left_panel.grid_propagate(False)
        left_panel.configure(width=215)

        tk.Label(
            left_panel,
            text="PROJE",
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(16, 5))
        tk.Label(
            left_panel,
            textvariable=self.folder_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            justify="left",
            anchor="w",
            wraplength=182,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=16, pady=(0, 18))

        tk.Label(
            left_panel,
            text="SINIF EKLE",
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(0, 5))
        class_input = tk.Frame(left_panel, bg=COLORS["surface"])
        class_input.pack(fill="x", padx=16)
        self.class_entry = tk.Entry(
            class_input,
            bg=COLORS["surface_light"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 10),
        )
        self.class_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.class_entry.bind("<Return>", self._on_add_category_event)
        self._create_button(
            class_input,
            "+",
            self._on_add_category,
            compact=True,
        ).pack(side="left", padx=(6, 0))

        self.class_listbox = tk.Listbox(
            left_panel,
            height=7,
            exportselection=False,
            bg=COLORS["surface_light"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent_dark"],
            selectforeground=COLORS["text"],
            highlightthickness=0,
            relief="flat",
            activestyle="none",
            font=("Segoe UI", 10),
        )
        self.class_listbox.pack(fill="x", padx=16, pady=(8, 8))
        self.class_listbox.bind("<<ListboxSelect>>", self._on_category_selected)

        self.lighting_check = tk.Checkbutton(
            left_panel,
            text="Karanlık görüntüyü aydınlat",
            variable=self.lighting_enabled,
            command=self._on_lighting_changed,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            activebackground=COLORS["surface"],
            activeforeground=COLORS["text"],
            selectcolor=COLORS["surface_light"],
            anchor="w",
            justify="left",
            wraplength=180,
            font=("Segoe UI", 9),
        )
        self.lighting_check.pack(fill="x", padx=12, pady=(8, 12))

        tk.Label(
            left_panel,
            text="İpucu\nBoş alanda sürükle: kutu çiz\nKutuyu seç: sil veya Delete\n← / →: görsel değiştir\nCtrl+S: tüm klasörü kaydet",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            justify="left",
            anchor="w",
            wraplength=182,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=16, pady=(12, 0))

        center_panel = tk.Frame(
            workspace,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        center_panel.grid(row=0, column=1, sticky="nsew")
        center_panel.grid_rowconfigure(0, weight=1)
        center_panel.grid_columnconfigure(1, weight=1)

        self._create_button(
            center_panel,
            "‹",
            self.previous_image,
            compact=True,
            large=True,
        ).grid(row=0, column=0, sticky="ns", padx=(10, 4), pady=10)

        self.preview_canvas = tk.Canvas(
            center_panel,
            bg=COLORS["surface_light"],
            highlightthickness=0,
            bd=0,
            cursor="crosshair",
        )
        self.preview_canvas.grid(row=0, column=1, sticky="nsew", padx=4, pady=10)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)
        self.preview_canvas.bind("<Motion>", self._on_cursor_motion)
        self.preview_canvas.bind("<Leave>", self._on_canvas_leave)
        self.preview_canvas.bind("<Button-1>", self._on_canvas_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_motion)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        self._create_button(
            center_panel,
            "›",
            self.next_image,
            compact=True,
            large=True,
        ).grid(row=0, column=2, sticky="ns", padx=(4, 10), pady=10)

        right_panel = self._create_panel(workspace)
        right_panel.grid(row=0, column=2, sticky="ns", padx=(12, 0))
        right_panel.grid_propagate(False)
        right_panel.configure(width=235)

        tk.Label(
            right_panel,
            textvariable=self.file_var,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            justify="left",
            anchor="w",
            wraplength=202,
            font=("Segoe UI", 11, "bold"),
        ).pack(fill="x", padx=16, pady=(16, 3))
        tk.Label(
            right_panel,
            textvariable=self.counter_var,
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            anchor="w",
            font=("Segoe UI", 10, "bold"),
        ).pack(fill="x", padx=16)
        tk.Label(
            right_panel,
            textvariable=self.lighting_status_var,
            bg=COLORS["surface"],
            fg=COLORS["warning"],
            justify="left",
            anchor="w",
            wraplength=202,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=16, pady=(8, 18))

        tk.Label(
            right_panel,
            text="KUTULAR",
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(0, 5))
        self.annotation_listbox = tk.Listbox(
            right_panel,
            height=12,
            exportselection=False,
            bg=COLORS["surface_light"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent_dark"],
            selectforeground=COLORS["text"],
            highlightthickness=0,
            relief="flat",
            activestyle="none",
            font=("Segoe UI", 9),
        )
        self.annotation_listbox.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self.annotation_listbox.bind(
            "<<ListboxSelect>>",
            self._on_annotation_selected,
        )
        tk.Label(
            right_panel,
            textvariable=self.annotation_count_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            anchor="w",
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=16, pady=(0, 8))
        self._create_button(
            right_panel,
            "SEÇİLİ KUTUYU SİL",
            self._delete_selected_annotation,
        ).pack(fill="x", padx=16, pady=(0, 16))

        status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            anchor="w",
            padx=26,
            pady=9,
            font=("Segoe UI", 9),
        )
        status_label.grid(row=2, column=0, sticky="ew")

    @staticmethod
    def _create_panel(parent: tk.Misc) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )

    @staticmethod
    def _create_button(
        parent: tk.Misc,
        text: str,
        command: Any,
        *,
        accent: bool = False,
        compact: bool = False,
        large: bool = False,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=COLORS["accent_dark"] if accent else COLORS["surface_light"],
            fg=COLORS["text"],
            activebackground=COLORS["accent"],
            activeforeground=COLORS["background"],
            relief="flat",
            borderwidth=0,
            padx=10 if compact else 14,
            pady=7 if compact else 9,
            width=3 if compact else None,
            cursor="hand2",
            font=("Segoe UI", 24 if large else 9, "bold"),
        )

    def _populate_categories(self) -> None:
        self.class_listbox.delete(0, tk.END)
        categories = sorted_categories(self.dataset)
        self.category_ids = [_record_id(category) for category in categories]

        for category in categories:
            self.class_listbox.insert(tk.END, str(category.get("name", "")))

        if not self.category_ids:
            self.active_category_id = None
            return
        if self.active_category_id not in self.category_ids:
            self.active_category_id = self.category_ids[0]

        selected_index = self.category_ids.index(self.active_category_id)
        self.class_listbox.selection_clear(0, tk.END)
        self.class_listbox.selection_set(selected_index)
        self.class_listbox.see(selected_index)

    def _on_add_category_event(self, _event: tk.Event) -> str:
        self._on_add_category()
        return "break"

    def _on_add_category(self) -> None:
        try:
            category_id = add_category(self.dataset, self.class_entry.get())
        except ValueError as error:
            self.status_var.set(str(error))
            return

        self.active_category_id = category_id
        self.class_entry.delete(0, tk.END)
        self._populate_categories()
        if self.output_file is not None:
            self._write_dataset()
        self.status_var.set(f"Aktif sınıf: {category_name(self.dataset, category_id)}")

    def _on_category_selected(self, _event: tk.Event) -> None:
        selection = self.class_listbox.curselection()
        if not selection:
            return
        self.active_category_id = self.category_ids[selection[0]]
        self.status_var.set(
            f"Aktif sınıf: {category_name(self.dataset, self.active_category_id)}"
        )

    def _on_lighting_changed(self) -> None:
        if self.current_image is not None:
            self._update_lighting_status()
            self._render_current_image()

    def _update_lighting_status(self) -> None:
        if self.current_image is None:
            self.lighting_status_var.set("Aydınlatma bekleniyor")
            return
        if not is_dark_image(self.current_image):
            self.lighting_status_var.set("Normal parlaklık")
        elif self.lighting_enabled.get():
            self.lighting_status_var.set("Karanlık görüntü · önizleme aydınlatıldı")
        else:
            self.lighting_status_var.set("Karanlık görüntü · orijinal önizleme")

    def choose_folder(self) -> None:
        initial_dir = str(self.folder) if self.folder and self.folder.exists() else str(Path.home())
        selected_folder = filedialog.askdirectory(
            title="Resim klasörünü seçin",
            initialdir=initial_dir,
        )
        if selected_folder:
            self.load_folder(Path(selected_folder))

    def load_folder(self, folder: Path) -> None:
        try:
            image_paths = scan_images(folder)
        except (FileNotFoundError, NotADirectoryError, OSError) as error:
            self.status_var.set(f"Klasör okunamadı: {error}")
            return

        self.folder = folder
        self.output_file = folder / COCO_FILENAME
        self.image_paths = image_paths
        self.current_index = 0
        self.current_image = None
        self.current_photo = None
        self.current_annotations = []
        self.selected_annotation_index = None

        try:
            self.dataset = load_coco_dataset(self.output_file)
        except ValueError as error:
            self.dataset = create_empty_coco_dataset()
            self.status_var.set(f"Mevcut COCO dosyası okunamadı: {error}")

        if not self.dataset.get("categories"):
            add_category(self.dataset, DEFAULT_CATEGORY_NAME)
        self.active_category_id = None
        self._populate_categories()
        self.folder_var.set(str(folder))
        self._load_current_image()

        if image_paths:
            self.status_var.set(
                f"{len(image_paths)} görsel bulundu. Boş alanda sürükleyerek kutu çizin."
            )
        else:
            self.status_var.set("Bu klasörde desteklenen görsel bulunamadı.")

    def previous_image(self) -> None:
        self._move_image(-1)

    def next_image(self) -> None:
        self._move_image(1)

    def _move_image(self, offset: int) -> None:
        if not self.image_paths:
            self.status_var.set("Önce desteklenen görseller içeren bir klasör açın.")
            return

        self._save_current_annotations()
        self.current_index = (self.current_index + offset) % len(self.image_paths)
        self._load_current_image()

    def _load_current_image(self) -> None:
        self.drag_start_image = None
        self.drag_current_image = None
        self.cursor_image_point = None
        self._hide_cursor_guides()
        self.selected_annotation_index = None

        if not self.image_paths:
            self.file_var.set("Bu klasörde desteklenen görsel yok")
            self.counter_var.set("0 / 0")
            self.annotation_count_var.set("0 kutu")
            self.current_image = None
            self.current_annotations = []
            self._refresh_annotation_list()
            self.preview_canvas.delete("all")
            self._draw_canvas_message("Desteklenen görsel bulunamadı")
            self._update_lighting_status()
            return

        current_path = self.image_paths[self.current_index]
        self.file_var.set(current_path.name)
        self.counter_var.set(f"{self.current_index + 1} / {len(self.image_paths)}")
        self.current_image = cv2.imread(str(current_path), cv2.IMREAD_COLOR)

        if self.current_image is None:
            self.current_annotations = []
            self._refresh_annotation_list()
            self.preview_canvas.delete("all")
            self._draw_canvas_message(f"Görüntü açılamadı\n{current_path.name}")
            self.status_var.set(f"Görüntü okunamadı: {current_path.name}")
            self._update_lighting_status()
            return

        self.current_annotations = annotations_for_image(
            self.dataset,
            current_path.name,
        )
        self._refresh_annotation_list()
        self._update_lighting_status()
        self._render_current_image()
        self.status_var.set("Boş alanda sürükleyerek kutu çizin · Ctrl+S ile kaydedin")

    def _sync_current_annotations(self) -> None:
        if self.current_image is None or not self.image_paths:
            return
        current_path = self.image_paths[self.current_index]
        height, width = self.current_image.shape[:2]
        image_id = register_image(self.dataset, current_path.name, width, height)
        replace_image_annotations(self.dataset, image_id, self.current_annotations)

    def _write_dataset(self) -> bool:
        if self.output_file is None:
            return False
        try:
            save_coco_dataset(self.output_file, self.dataset)
        except (OSError, TypeError, ValueError) as error:
            self.status_var.set(f"COCO kaydedilemedi: {error}")
            return False
        return True

    def _save_current_annotations(self) -> bool:
        self._sync_current_annotations()
        return self._write_dataset()

    def _save_project(self, include_all_images: bool = True) -> None:
        if self.output_file is None:
            self.status_var.set("Önce bir resim klasörü açın.")
            return

        self._sync_current_annotations()
        if include_all_images:
            register_image_files(self.dataset, self.image_paths)
        if self._write_dataset():
            self.status_var.set(f"COCO kaydedildi: {self.output_file.name}")

    def _on_save_project(self) -> None:
        self._save_project(include_all_images=True)

    def _refresh_annotation_list(self) -> None:
        self.annotation_listbox.delete(0, tk.END)
        for index, annotation in enumerate(self.current_annotations):
            x, y, width, height = annotation.bbox
            label = category_name(self.dataset, annotation.category_id)
            self.annotation_listbox.insert(
                tk.END,
                f"{index + 1}. {label}  ({x:.0f}, {y:.0f}, {width:.0f}, {height:.0f})",
            )

        self.annotation_count_var.set(f"{len(self.current_annotations)} kutu")
        self._set_annotation_selection(self.selected_annotation_index)

    def _set_annotation_selection(self, index: int | None) -> None:
        self.selected_annotation_index = index
        self.annotation_listbox.selection_clear(0, tk.END)
        if index is not None and 0 <= index < len(self.current_annotations):
            self.annotation_listbox.selection_set(index)
            self.annotation_listbox.see(index)

    def _on_annotation_selected(self, _event: tk.Event) -> None:
        selection = self.annotation_listbox.curselection()
        if not selection:
            return
        self.selected_annotation_index = selection[0]
        self._render_current_image()

    def _delete_selected_annotation(self) -> None:
        index = self.selected_annotation_index
        if index is None or not (0 <= index < len(self.current_annotations)):
            self.status_var.set("Silmek için önce bir kutu seçin.")
            return

        del self.current_annotations[index]
        next_index = min(index, len(self.current_annotations) - 1)
        self._set_annotation_selection(next_index if next_index >= 0 else None)
        self._refresh_annotation_list()
        self._render_current_image()
        self._save_current_annotations()
        self.status_var.set("Kutu silindi.")

    def _on_canvas_press(self, event: tk.Event) -> None:
        if self.current_image is None or self.display_transform is None:
            return

        self.preview_canvas.focus_set()
        image_point = canvas_to_image_point(
            (float(event.x), float(event.y)),
            self.display_transform,
        )
        image_height, image_width = self.current_image.shape[:2]
        image_point = (
            max(0.0, min(float(image_width), image_point[0])),
            max(0.0, min(float(image_height), image_point[1])),
        )

        for index in range(len(self.current_annotations) - 1, -1, -1):
            x, y, width, height = self.current_annotations[index].bbox
            if x <= image_point[0] <= x + width and y <= image_point[1] <= y + height:
                self._set_annotation_selection(index)
                self._render_current_image()
                return

        self._set_annotation_selection(None)
        self.drag_start_image = image_point
        self.drag_current_image = image_point
        self._render_current_image()

    def _on_canvas_motion(self, event: tk.Event) -> None:
        self._update_cursor_point(event)
        if self.drag_start_image is None or self.display_transform is None:
            return
        image_height, image_width = self.current_image.shape[:2]  # type: ignore[union-attr]
        image_point = canvas_to_image_point(
            (float(event.x), float(event.y)),
            self.display_transform,
        )
        self.drag_current_image = (
            max(0.0, min(float(image_width), image_point[0])),
            max(0.0, min(float(image_height), image_point[1])),
        )
        self._render_current_image()

    def _on_cursor_motion(self, event: tk.Event) -> None:
        self._update_cursor_point(event)

    def _update_cursor_point(self, event: tk.Event) -> None:
        if self.current_image is None or self.display_transform is None:
            self.cursor_image_point = None
            self._hide_cursor_guides()
            return

        image_height, image_width = self.current_image.shape[:2]
        top_left = image_to_canvas_point((0.0, 0.0), self.display_transform)
        bottom_right = image_to_canvas_point(
            (float(image_width), float(image_height)),
            self.display_transform,
        )
        canvas_x = float(event.x)
        canvas_y = float(event.y)
        if not (
            top_left[0] <= canvas_x <= bottom_right[0]
            and top_left[1] <= canvas_y <= bottom_right[1]
        ):
            self.cursor_image_point = None
            self._hide_cursor_guides()
            return

        image_point = canvas_to_image_point(
            (canvas_x, canvas_y),
            self.display_transform,
        )
        self.cursor_image_point = (
            max(0.0, min(float(image_width), image_point[0])),
            max(0.0, min(float(image_height), image_point[1])),
        )
        self._render_cursor_guides()

    def _on_canvas_leave(self, _event: tk.Event) -> None:
        self.cursor_image_point = None
        self._hide_cursor_guides()

    def _hide_cursor_guides(self) -> None:
        if self.cursor_guide_ids is None:
            return
        for item_id in self.cursor_guide_ids:
            self.preview_canvas.delete(item_id)
        self.cursor_guide_ids = None

    def _render_cursor_guides(self) -> None:
        if (
            self.current_image is None
            or self.display_transform is None
            or self.cursor_image_point is None
        ):
            self._hide_cursor_guides()
            return

        image_height, image_width = self.current_image.shape[:2]
        image_top_left = image_to_canvas_point((0.0, 0.0), self.display_transform)
        image_bottom_right = image_to_canvas_point(
            (float(image_width), float(image_height)),
            self.display_transform,
        )
        cursor_x, cursor_y = image_to_canvas_point(
            self.cursor_image_point,
            self.display_transform,
        )
        label_x = cursor_x + 8
        label_y = cursor_y + 8
        if label_x + 110 > image_bottom_right[0]:
            label_x = cursor_x - 110
        if label_y + 20 > image_bottom_right[1]:
            label_y = cursor_y - 20
        coordinate_text = (
            f"x: {self.cursor_image_point[0]:.0f}  "
            f"y: {self.cursor_image_point[1]:.0f}"
        )

        if self.cursor_guide_ids is None:
            vertical_id = self.preview_canvas.create_line(
                cursor_x,
                image_top_left[1],
                cursor_x,
                image_bottom_right[1],
                fill=COLORS["warning"],
                width=1,
                dash=(4, 4),
            )
            horizontal_id = self.preview_canvas.create_line(
                image_top_left[0],
                cursor_y,
                image_bottom_right[0],
                cursor_y,
                fill=COLORS["warning"],
                width=1,
                dash=(4, 4),
            )
            text_id = self.preview_canvas.create_text(
                label_x,
                label_y,
                text=coordinate_text,
                anchor="nw",
                fill=COLORS["warning"],
                font=("Segoe UI", 9, "bold"),
            )
            self.cursor_guide_ids = (vertical_id, horizontal_id, text_id)
            return

        vertical_id, horizontal_id, text_id = self.cursor_guide_ids
        self.preview_canvas.coords(
            vertical_id,
            cursor_x,
            image_top_left[1],
            cursor_x,
            image_bottom_right[1],
        )
        self.preview_canvas.coords(
            horizontal_id,
            image_top_left[0],
            cursor_y,
            image_bottom_right[0],
            cursor_y,
        )
        self.preview_canvas.coords(text_id, label_x, label_y)
        self.preview_canvas.itemconfigure(text_id, text=coordinate_text)

    def _on_canvas_release(self, _event: tk.Event) -> None:
        if self.drag_start_image is None or self.current_image is None:
            return

        start = self.drag_start_image
        end = self.drag_current_image or start
        self.drag_start_image = None
        self.drag_current_image = None

        height, width = self.current_image.shape[:2]
        bbox = normalize_box(start[0], start[1], end[0], end[1], width, height)
        if bbox is None:
            self._render_current_image()
            self.status_var.set("Kutu çok küçük; en az birkaç piksel genişlik ve yükseklik gerekli.")
            return
        if self.active_category_id is None:
            self._render_current_image()
            self.status_var.set("Önce bir sınıf seçin veya ekleyin.")
            return

        self.current_annotations.append(
            BoxAnnotation(category_id=self.active_category_id, bbox=bbox)
        )
        self._set_annotation_selection(len(self.current_annotations) - 1)
        self._refresh_annotation_list()
        self._render_current_image()
        self._save_current_annotations()
        self.status_var.set("Kutu kaydedildi.")

    def _render_current_image(self) -> None:
        if self.current_image is None:
            return

        canvas_width = self.preview_canvas.winfo_width()
        canvas_height = self.preview_canvas.winfo_height()
        if canvas_width < 2 or canvas_height < 2:
            return

        image_height, image_width = self.current_image.shape[:2]
        self.display_transform = fit_image_transform(
            image_width,
            image_height,
            canvas_width,
            canvas_height,
        )
        display_image = prepare_display_image(
            self.current_image,
            self.lighting_enabled.get(),
        )
        target_size = (
            max(int(round(image_width * self.display_transform.scale)), 1),
            max(int(round(image_height * self.display_transform.scale)), 1),
        )
        interpolation = (
            cv2.INTER_AREA
            if self.display_transform.scale < 1
            else cv2.INTER_LINEAR
        )
        rendered = cv2.resize(display_image, target_size, interpolation=interpolation)
        rendered_rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        encoded_success, encoded_image = cv2.imencode(".png", rendered_rgb)
        if not encoded_success:
            self.current_photo = None
            self.preview_canvas.delete("all")
            self._draw_canvas_message("Görüntü ekrana hazırlanamadı")
            return

        self.current_photo = tk.PhotoImage(data=encoded_image.tobytes())
        self.preview_canvas.delete("all")
        self.cursor_guide_ids = None
        self.preview_canvas.create_image(
            canvas_width / 2,
            canvas_height / 2,
            image=self.current_photo,
            anchor="center",
        )

        for index, annotation in enumerate(self.current_annotations):
            x, y, width, height = annotation.bbox
            top_left = image_to_canvas_point((x, y), self.display_transform)
            bottom_right = image_to_canvas_point(
                (x + width, y + height),
                self.display_transform,
            )
            selected = index == self.selected_annotation_index
            outline = COLORS["success"] if selected else COLORS["accent"]
            self.preview_canvas.create_rectangle(
                top_left[0],
                top_left[1],
                bottom_right[0],
                bottom_right[1],
                outline=outline,
                width=3 if selected else 2,
            )
            self.preview_canvas.create_text(
                top_left[0] + 4,
                top_left[1] + 4,
                text=category_name(self.dataset, annotation.category_id),
                anchor="nw",
                fill=outline,
                font=("Segoe UI", 9, "bold"),
            )

        if self.drag_start_image is not None and self.drag_current_image is not None:
            start = image_to_canvas_point(
                self.drag_start_image,
                self.display_transform,
            )
            end = image_to_canvas_point(
                self.drag_current_image,
                self.display_transform,
            )
            self.preview_canvas.create_rectangle(
                start[0],
                start[1],
                end[0],
                end[1],
                outline=COLORS["warning"],
                width=2,
                dash=(6, 4),
            )

        self._render_cursor_guides()

    def _draw_canvas_message(self, message: str) -> None:
        self.preview_canvas.create_text(
            self.preview_canvas.winfo_width() / 2,
            self.preview_canvas.winfo_height() / 2,
            text=message,
            fill=COLORS["muted"],
            justify="center",
            font=("Segoe UI", 13),
        )

    def _on_preview_resize(self, _event: tk.Event) -> None:
        if self.current_image is not None:
            self._render_current_image()

    def _text_input_has_focus(self) -> bool:
        focused_widget = self.root.focus_get()
        return isinstance(focused_widget, (tk.Entry, tk.Listbox))

    def _on_previous(self, _event: tk.Event) -> str | None:
        if self._text_input_has_focus():
            return None
        self.previous_image()
        return "break"

    def _on_next(self, _event: tk.Event) -> str | None:
        if self._text_input_has_focus():
            return None
        self.next_image()
        return "break"

    def _on_delete_key(self, _event: tk.Event) -> str | None:
        if self._text_input_has_focus():
            return None
        self._delete_selected_annotation()
        return "break"

    def _on_save_shortcut(self, _event: tk.Event) -> str:
        self._save_project(include_all_images=True)
        return "break"

    def _on_close(self) -> None:
        if self.output_file is not None:
            self._save_current_annotations()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CocoLabelingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
