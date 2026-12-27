"""Download and verify four numerical files from a fixed upstream commit."""

import argparse
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen


REVISION = "f19b7965c914e1f59631f902e3a2bccfbd16080c"
BASE = "https://raw.githubusercontent.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics/"
DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {
    "train": ("dat_train.csv", (1258, 56), "4fce0b3ee630c5d23b5fe0408bc43f51c90705da0a1af1226c26e7606c14bf7a"),
    "test": ("dat_test.csv", (301, 56), "2ae43ef72803d27bcef5fd955f3513cab8137bb39d5b3fd6fdfd815b5eb4e512"),
    "distance": ("dat_test_dsep.csv", (165, 58), "c2d7309fa5e0d98eb1ba8f33a6bd72c3bf5027a9092d2d6eec7f72144e773775"),
    "oxygen": ("dat_test_o2.csv", (134, 57), "2ab2e64775b27d2be1808bbe778926968d2fe90efba53687b75e7e26501cbb41"),
}


def verify(content, key):
    name, _, expected = FILES[key]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 mismatch. Check upstream version and line endings.")


def fetch(folder=DATA):
    folder.mkdir(parents=True, exist_ok=True)
    for key, (name, _, _) in FILES.items():
        dest = folder / name
        if dest.exists():
            verify(dest.read_bytes(), key)
        else:
            url = f"{BASE}{REVISION}/{name}"
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=60) as response:
                        content = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            verify(content, key)
            with dest.open("xb") as output:
                output.write(content)
        print(f"{name}  SHA-256 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    fetch(parser.parse_args().data)
