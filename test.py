# bu dosyanın amacı bir klasördeki resimleri modele tek tek vererek modelin tahmin etmesini sağlamaktır.
# çıktı olarak sadece bir txt dosyasında modelin düşük confidence skoru ürettiği tahminleri ekler.

import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
import time

MODEL = "models/v2/best.onnx"
FOLDER = Path(r"D:\Medias\images\pos-karasu\has-ocr-result\false")

HARD_IMAGES_TXT = FOLDER / "hard_images.txt"

THREADS = 4
STRIDES = (8, 16, 32, 64)
REG_MAX = 7
DRAW_THRESHOLD = 0.35
HARD_THRESHOLD = 0.60
NMS_IOU_THRESHOLD = 0.60
MAX_DETECTIONS = 100
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

options = ort.SessionOptions()
options.intra_op_num_threads = THREADS

session = ort.InferenceSession(
    MODEL,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

inp = session.get_inputs()[0]
input_name = inp.name
_, _, INPUT_HEIGHT, INPUT_WIDTH = inp.shape
INPUT_HEIGHT = int(INPUT_HEIGHT)
INPUT_WIDTH = int(INPUT_WIDTH)


def generate_center_priors(input_height, input_width):
    centers = []
    level_strides = []

    for stride in STRIDES:
        feature_height = int(np.ceil(input_height / stride))
        feature_width = int(np.ceil(input_width / stride))

        y, x = np.meshgrid(
            np.arange(feature_height, dtype=np.float32) * stride,
            np.arange(feature_width, dtype=np.float32) * stride,
            indexing="ij",
        )

        centers.append(
            np.stack((x, y), axis=-1).reshape(-1, 2)
        )

        level_strides.append(
            np.full(
                feature_height * feature_width,
                stride,
                dtype=np.float32
            )
        )

    return np.concatenate(centers), np.concatenate(level_strides)


def decode_predictions(output, input_height, input_width):
    output = output[0]

    expected_channels = 1 + 4 * (REG_MAX + 1)

    if output.shape[1] != expected_channels:
        raise ValueError(
            f"Beklenmeyen ONNX çıktı şekli: {output.shape}. "
            f"Beklenen kanal sayısı: {expected_channels}"
        )

    scores = output[:, 0]

    regression = output[:, 1:].reshape(
        -1,
        4,
        REG_MAX + 1
    )

    regression = regression - regression.max(
        axis=2,
        keepdims=True
    )

    probabilities = np.exp(regression)

    probabilities /= probabilities.sum(
        axis=2,
        keepdims=True
    )

    bins = np.arange(
        REG_MAX + 1,
        dtype=np.float32
    )

    distances = (
        probabilities * bins
    ).sum(axis=2)

    centers, strides = generate_center_priors(
        input_height,
        input_width
    )

    if len(centers) != len(distances):
        raise ValueError(
            f"Merkez sayısı ({len(centers)}) ile çıktı sayısı "
            f"({len(distances)}) eşleşmiyor."
        )

    distances *= strides[:, None]

    boxes = np.empty(
        (len(distances), 4),
        dtype=np.float32
    )

    boxes[:, 0] = centers[:, 0] - distances[:, 0]
    boxes[:, 1] = centers[:, 1] - distances[:, 1]
    boxes[:, 2] = centers[:, 0] + distances[:, 2]
    boxes[:, 3] = centers[:, 1] + distances[:, 3]

    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]],
        0,
        input_width
    )

    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]],
        0,
        input_height
    )

    valid = scores >= DRAW_THRESHOLD

    boxes = boxes[valid]
    scores = scores[valid]

    if len(boxes) == 0:
        return boxes, scores

    boxes_xywh = np.column_stack(
        (
            boxes[:, 0],
            boxes[:, 1],
            boxes[:, 2] - boxes[:, 0],
            boxes[:, 3] - boxes[:, 1],
        )
    )

    indices = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(),
        scores.tolist(),
        DRAW_THRESHOLD,
        NMS_IOU_THRESHOLD,
    )

    indices = np.asarray(
        indices,
        dtype=np.int32
    ).reshape(-1)

    if len(indices) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )

    order = np.argsort(
        scores[indices]
    )[::-1][:MAX_DETECTIONS]

    indices = indices[order]

    return boxes[indices], scores[indices]


def main():
    image_paths = sorted(
        path
        for path in FOLDER.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"Toplam görsel: {len(image_paths)}")

    start_time = time.perf_counter()

    count = 0
    hard_count = 0

    with HARD_IMAGES_TXT.open(
        "w",
        encoding="utf-8"
    ) as hard_file:

        hard_file.write(
            "image_name\tmax_confidence\tdetection_count\n"
        )

        for path in image_paths:
            image = cv2.imread(str(path))

            if image is None:
                print(f"SKIP - okunamadı: {path.name}")
                continue

            resized = cv2.resize(
                image,
                (INPUT_WIDTH, INPUT_HEIGHT)
            )

            resized = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2RGB
            )

            resized = resized.astype(
                np.float32
            ) / 255.0

            resized = resized.transpose(
                2, 0, 1
            )[None]

            output = session.run(
                None,
                {input_name: resized}
            )[0]

            boxes, scores = decode_predictions(
                output,
                INPUT_HEIGHT,
                INPUT_WIDTH,
            )

            max_score = (
                float(scores.max())
                if len(scores)
                else 0.0
            )

            count += 1

            is_hard = (
                len(scores) == 0
                or max_score <= HARD_THRESHOLD
            )

            if is_hard:
                hard_count += 1

                hard_file.write(
                    f"{path.name}\t"
                    f"{max_score:.4f}\t"
                    f"{len(scores)}\n"
                )

            print(
                f"{count}-) {path.name}: "
                f"max %{max_score * 100:.2f}, "
                f"detections={len(scores)}"
            )

    elapsed = time.perf_counter() - start_time

    print()
    print(f"İşlenen görsel: {count}")
    print(f"Zor görsel: {hard_count}")
    print(f"Toplam süre: {elapsed:.2f} saniye")

    if count > 0:
        print(
            f"Görsel başına ortalama: "
            f"{elapsed / count * 1000:.2f} ms"
        )

        print(
            f"Ortalama hız: "
            f"{count / elapsed:.2f} görsel/sn"
        )

    print(f"Zor görsel listesi: {HARD_IMAGES_TXT}")


if __name__ == "__main__":
    main()