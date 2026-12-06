from pathlib import Path
from random import Random
from shutil import copy2

captures = Path("data/board_captures")
dataset = Path("data/ASL_Gestures_36_Classes")
rng = Random(42)

for label_dir in sorted(captures.iterdir()):
	if not label_dir.is_dir():
		continue

	images = sorted(label_dir.glob("*.jpg"))
	if not images:
		continue

	rng.shuffle(images)
	test_count = min(len(images) - 1, max(1, round(len(images) * 0.2))) if len(images) > 1 else 0
	test_names = {image.name for image in images[:test_count]}

	for image in images:
		split = "test" if image.name in test_names else "train"
		target = dataset / split / label_dir.name
		if not target.is_dir():
			raise ValueError(f"No matching dataset folder: {target}")

		# Keep this capture in only one split, including copies from the earlier approach.
		other_split = "train" if split == "test" else "test"
		previous = dataset / other_split / label_dir.name / image.name
		if previous.exists():
			previous.unlink()

		copy2(image, target / image.name)
