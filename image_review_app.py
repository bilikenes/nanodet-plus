# sağ-sol yön tuşlarıyla bir klasördeki resimler arasında geçiş yapılabilir.
# enter tuşuna basıldığında ilgili resim txt dosyasına kaydedilir.
 
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2


IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
OUTPUT_FILENAME = "selected_images.txt"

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


def load_saved_names(output_file: Path) -> set[str]:
    """Load non-empty image names already written to the output file."""

    if not output_file.exists():
        return set()

    return {
        line.strip()
        for line in output_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def append_image_name(output_file: Path, image_name: str) -> bool:
    """Append *image_name* once and report whether a new line was written."""

    normalized_name = image_name.strip()
    if not normalized_name:
        raise ValueError("Kaydedilecek resim adı boş olamaz.")

    saved_names = load_saved_names(output_file)
    saved_keys = {name.casefold() for name in saved_names}
    if normalized_name.casefold() in saved_keys:
        return False

    with output_file.open("a", encoding="utf-8", newline="") as file:
        file.write(f"{normalized_name}\n")
    return True


class ImageReviewApp:
    """Small dark-mode app for reviewing and recording image names."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Image Reviewer")
        self.root.geometry("1100x760")
        self.root.minsize(760, 560)
        self.root.configure(bg=COLORS["background"])

        self.folder: Path | None = None
        self.output_file: Path | None = None
        self.image_paths: list[Path] = []
        self.current_index = 0
        self.current_image = None
        self.current_photo: tk.PhotoImage | None = None
        self.saved_names: set[str] = set()
        self.saved_label: tk.Label | None = None

        self.folder_var = tk.StringVar(value="Henüz klasör seçilmedi")
        self.file_var = tk.StringVar(value="Resim seçmek için bir klasör açın")
        self.counter_var = tk.StringVar(value="0 / 0")
        self.saved_var = tk.StringVar(value="KAYIT YOK")
        self.status_var = tk.StringVar(
            value="Klasör açın, ardından ← / → ile gezinin ve Enter ile kaydedin."
        )

        self._build_ui()
        self.root.bind_all("<Left>", self._on_previous)
        self.root.bind_all("<Right>", self._on_next)
        self.root.bind_all("<Return>", self._on_save)

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        header = tk.Frame(self.root, bg=COLORS["background"])
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 14))
        header.grid_columnconfigure(1, weight=1)

        title = tk.Label(
            header,
            text="IMAGE REVIEWER",
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=("Segoe UI", 20, "bold"),
        )
        title.grid(row=0, column=0, sticky="w")

        subtitle = tk.Label(
            header,
            text="Resimleri sırayla incele, seçtiklerini dosyaya kaydet",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 10),
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(3, 0))

        open_button = tk.Button(
            header,
            text="KLASÖR AÇ",
            command=self.choose_folder,
            bg=COLORS["accent_dark"],
            fg=COLORS["text"],
            activebackground=COLORS["accent"],
            activeforeground=COLORS["background"],
            relief="flat",
            borderwidth=0,
            padx=18,
            pady=9,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        )
        open_button.grid(row=0, column=1, rowspan=2, sticky="e")

        workspace = tk.Frame(
            self.root,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        workspace.grid(row=1, column=0, sticky="nsew", padx=28, pady=0)
        workspace.grid_rowconfigure(1, weight=1)
        workspace.grid_columnconfigure(1, weight=1)

        folder_label = tk.Label(
            workspace,
            textvariable=self.folder_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            anchor="w",
            font=("Segoe UI", 9),
        )
        folder_label.grid(
            row=0,
            column=0,
            columnspan=3,
            sticky="ew",
            padx=20,
            pady=(14, 8),
        )

        previous_button = self._create_navigation_button(
            workspace,
            "‹",
            self.previous_image,
        )
        previous_button.grid(row=1, column=0, sticky="ns", padx=(12, 4), pady=12)

        self.preview_canvas = tk.Canvas(
            workspace,
            bg=COLORS["surface_light"],
            highlightthickness=0,
            bd=0,
        )
        self.preview_canvas.grid(row=1, column=1, sticky="nsew", padx=4, pady=12)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)

        next_button = self._create_navigation_button(
            workspace,
            "›",
            self.next_image,
        )
        next_button.grid(row=1, column=2, sticky="ns", padx=(4, 12), pady=12)

        footer = tk.Frame(self.root, bg=COLORS["background"])
        footer.grid(row=2, column=0, sticky="ew", padx=28, pady=(14, 22))
        footer.grid_columnconfigure(0, weight=1)

        file_label = tk.Label(
            footer,
            textvariable=self.file_var,
            bg=COLORS["background"],
            fg=COLORS["text"],
            anchor="w",
            font=("Segoe UI", 13, "bold"),
        )
        file_label.grid(row=0, column=0, sticky="w")

        counter_label = tk.Label(
            footer,
            textvariable=self.counter_var,
            bg=COLORS["background"],
            fg=COLORS["accent"],
            font=("Segoe UI", 12, "bold"),
        )
        counter_label.grid(row=0, column=1, sticky="e", padx=(12, 0))

        self.saved_label = tk.Label(
            footer,
            textvariable=self.saved_var,
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        )
        self.saved_label.grid(row=1, column=0, sticky="w", pady=(5, 0))

        output_label = tk.Label(
            footer,
            text=f"Kayıt dosyası: {OUTPUT_FILENAME}",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        output_label.grid(row=1, column=1, sticky="e", pady=(5, 0))

        status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            anchor="w",
            padx=28,
            pady=9,
            font=("Segoe UI", 9),
        )
        status_label.grid(row=3, column=0, sticky="ew")

    @staticmethod
    def _create_navigation_button(
        parent: tk.Misc,
        text: str,
        command: object,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=COLORS["surface_light"],
            fg=COLORS["text"],
            activebackground=COLORS["accent_dark"],
            activeforeground=COLORS["text"],
            relief="flat",
            borderwidth=0,
            width=3,
            cursor="hand2",
            font=("Segoe UI", 30, "bold"),
        )

    def choose_folder(self) -> None:
        initial_dir = str(self.folder) if self.folder else str(Path.home())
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
        self.output_file = folder / OUTPUT_FILENAME
        self.image_paths = image_paths
        self.current_index = 0
        self.current_image = None
        self.current_photo = None

        try:
            self.saved_names = load_saved_names(self.output_file)
        except (OSError, UnicodeError) as error:
            self.saved_names = set()
            self.status_var.set(f"Kayıt dosyası okunamadı: {error}")
        else:
            self.status_var.set(
                f"{len(image_paths)} resim bulundu. ← / → ile gezinin, Enter ile kaydedin."
            )

        self.folder_var.set(str(folder))
        self._load_current_image()

    def previous_image(self) -> None:
        self._move_image(-1)

    def next_image(self) -> None:
        self._move_image(1)

    def _move_image(self, offset: int) -> None:
        if not self.image_paths:
            self.status_var.set("Bu klasörde desteklenen resim bulunamadı.")
            return

        self.current_index = (self.current_index + offset) % len(self.image_paths)
        self._load_current_image()

    def _load_current_image(self) -> None:
        if not self.image_paths:
            self.file_var.set("Bu klasörde desteklenen resim yok")
            self.counter_var.set("0 / 0")
            self.saved_var.set("KAYIT YOK")
            if self.saved_label is not None:
                self.saved_label.configure(fg=COLORS["muted"])
            self.current_image = None
            self.current_photo = None
            self.preview_canvas.delete("all")
            self._draw_canvas_message("Desteklenen resim bulunamadı")
            return

        current_path = self.image_paths[self.current_index]
        self.file_var.set(current_path.name)
        self.counter_var.set(f"{self.current_index + 1} / {len(self.image_paths)}")
        self._update_saved_indicator(current_path.name)

        self.current_image = cv2.imread(str(current_path), cv2.IMREAD_COLOR)
        if self.current_image is None:
            self.current_photo = None
            self.preview_canvas.delete("all")
            self._draw_canvas_message(f"Görüntü açılamadı\n{current_path.name}")
            self.status_var.set(f"Görüntü okunamadı: {current_path.name}")
            return

        self.status_var.set("← / → ile gezin · Enter ile dosya adına kaydedin")
        self._render_current_image()

    def _render_current_image(self) -> None:
        if self.current_image is None:
            return

        canvas_width = self.preview_canvas.winfo_width()
        canvas_height = self.preview_canvas.winfo_height()
        if canvas_width < 2 or canvas_height < 2:
            return

        image_height, image_width = self.current_image.shape[:2]
        available_width = max(canvas_width - 36, 1)
        available_height = max(canvas_height - 36, 1)
        scale = min(available_width / image_width, available_height / image_height)
        target_size = (
            max(int(image_width * scale), 1),
            max(int(image_height * scale), 1),
        )

        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rendered = cv2.resize(self.current_image, target_size, interpolation=interpolation)
        encoded_success, encoded_image = cv2.imencode(".png", rendered)
        if not encoded_success:
            self.current_photo = None
            self.preview_canvas.delete("all")
            self._draw_canvas_message("Görüntü ekrana hazırlanamadı")
            return

        self.current_photo = tk.PhotoImage(data=encoded_image.tobytes())
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self.current_photo,
            anchor="center",
        )

    def _draw_canvas_message(self, message: str) -> None:
        self.preview_canvas.create_text(
            self.preview_canvas.winfo_width() // 2,
            self.preview_canvas.winfo_height() // 2,
            text=message,
            fill=COLORS["muted"],
            justify="center",
            font=("Segoe UI", 13),
        )

    def _on_preview_resize(self, _event: tk.Event) -> None:
        if self.current_image is not None:
            self._render_current_image()

    def _update_saved_indicator(self, image_name: str) -> None:
        saved = image_name.casefold() in {
            name.casefold() for name in self.saved_names
        }
        if saved:
            self.saved_var.set("✓ KAYITLI")
            if self.saved_label is not None:
                self.saved_label.configure(fg=COLORS["success"])
        else:
            self.saved_var.set("KAYIT BEKLİYOR")
            if self.saved_label is not None:
                self.saved_label.configure(fg=COLORS["warning"])

    def save_current_image_name(self) -> None:
        if not self.image_paths or self.output_file is None:
            self.status_var.set("Önce bir resim klasörü açın.")
            return

        image_name = self.image_paths[self.current_index].name
        try:
            was_added = append_image_name(self.output_file, image_name)
        except (OSError, UnicodeError, ValueError) as error:
            self.status_var.set(f"Kayıt yapılamadı: {error}")
            return

        if was_added:
            self.saved_names.add(image_name)
            self.status_var.set(f"Kaydedildi: {image_name}")
        else:
            self.status_var.set(f"Zaten kayıtlı: {image_name}")
        self._update_saved_indicator(image_name)

    def _on_previous(self, _event: tk.Event) -> str:
        self.previous_image()
        return "break"

    def _on_next(self, _event: tk.Event) -> str:
        self.next_image()
        return "break"

    def _on_save(self, _event: tk.Event) -> str:
        self.save_current_image_name()
        return "break"


def main() -> None:
    root = tk.Tk()
    ImageReviewApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
