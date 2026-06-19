import os
from pathlib import Path


def load_env_file(path: str = ".env") -> None:
	env_path = Path(path)
	if not env_path.exists():
		return

	for line in env_path.read_text().splitlines():
		stripped = line.strip()
		if not stripped or stripped.startswith("#") or "=" not in stripped:
			continue

		key, value = stripped.split("=", 1)
		os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()

# Model used only for complexity classification.
CLASSIFIER_MODEL = "gpt-4.1-mini"