"""Export one held-out image per class for the ESP32 startup model check."""

import argparse
import json
import random
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "data" / "ASL_Gestures_36_Classes" / "test"
DEFAULT_OUTPUT = ROOT / "include" / "kws_test_data.h"
IMAGE_SIZE = (128, 128)


def export_samples(dataset: Path, output: Path, seed: int) -> None:
    classes = sorted(path for path in dataset.iterdir() if path.is_dir())
    if not classes:
        raise FileNotFoundError(f"No class folders found in {dataset}")

    rng = random.Random(seed)
    samples = []
    for class_dir in classes:
        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        )
        if not images:
            raise FileNotFoundError(f"No JPEG test images found in {class_dir}")

        source = rng.choice(images)
        with Image.open(source) as image:
            image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
            encoded = BytesIO()
            image.save(encoded, format="JPEG", quality=95, subsampling=0)
        samples.append((class_dir.name, source.name, encoded.getvalue()))

    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "struct KwsTestSample {",
        "  const char* label;",
        "  const char* filename;",
        "  const uint8_t* jpeg;",
        "  size_t jpeg_size;",
        "};",
        "",
    ]
    for index, (_, _, jpeg) in enumerate(samples):
        rows = [
            "  " + ", ".join(f"0x{byte:02x}" for byte in jpeg[offset : offset + 16])
            for offset in range(0, len(jpeg), 16)
        ]
        lines.extend(
            [
                f"static const uint8_t kKwsTestImage{index}[] = {{",
                ",\n".join(rows),
                "};",
                "",
            ]
        )

    lines.append("static const KwsTestSample kKwsTestSamples[] = {")
    for index, (label, filename, jpeg) in enumerate(samples):
        lines.append(
            f"  {{{json.dumps(label)}, {json.dumps(filename)}, "
            f"kKwsTestImage{index}, sizeof(kKwsTestImage{index})}},"
        )
    lines.extend(
        [
            "};",
            "constexpr size_t kKwsTestSampleCount =",
            "    sizeof(kKwsTestSamples) / sizeof(kKwsTestSamples[0]);",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    print(f"Exported {len(samples)} held-out samples to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    export_samples(args.dataset, args.output, args.seed)


if __name__ == "__main__":
    main()
