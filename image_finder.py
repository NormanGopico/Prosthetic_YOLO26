
import os
import re
import time
from pathlib import Path

import requests

# ==========================================
# PIXABAY API CONFIGURATION
# ==========================================

API_KEY = os.environ.get("PIXABAY_API_KEY", "").strip()
API_URL = "https://pixabay.com/api/"

# Save images beside this Python file
SAVE_DIR = Path(__file__).resolve().parent / "images"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "PixabayProjectDownloader/1.0"
})


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def safe_name(text):
    """Convert a search keyword into a safe folder name."""
    return re.sub(
        r"[^a-zA-Z0-9_-]+", "_", text
    ).strip("_") or "image"


def search_images(keyword, count):
    """Search Pixabay for matching photos."""
    if not API_KEY:
        raise ValueError(
            "PIXABAY_API_KEY environment variable is not set."
        )

    response = session.get(
        API_URL,
        params={
            "key": API_KEY,
            "q": keyword,
            "image_type": "photo",
            "safesearch": "true",
            "per_page": max(3, min(count, 200)),
        },
        timeout=30,
    )

    if not response.ok:
        print(f"\nPixabay API error: {response.status_code}")
        print("Details:", response.text[:1000])
        response.raise_for_status()

    return response.json().get("hits", [])


def download_images(keyword, count):
    """Download matching images into a keyword-specific folder."""
    folder = SAVE_DIR / safe_name(keyword)
    folder.mkdir(parents=True, exist_ok=True)

    print(f"\nSearching Pixabay for: {keyword}")

    hits = search_images(keyword, count)

    if not hits:
        print("No matching images found.")
        return

    downloaded = 0
    skipped = 0

    for item in hits:
        if downloaded >= count:
            break

        image_url = (
            item.get("largeImageURL")
            or item.get("webformatURL")
        )

        if not image_url:
            continue

        image_id = str(item.get("id", downloaded + 1))
        path = folder / f"{image_id}.jpg"

        if path.exists():
            print(f"Already exists: {path.name}")
            skipped += 1
            continue

        try:
            response = session.get(image_url, timeout=45)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")

            if not content_type.startswith("image/"):
                print(f"Skipped non-image response: {image_id}")
                continue

            path.write_bytes(response.content)
            downloaded += 1

            print(f"Downloaded {downloaded}/{count}: {path.name}")
            time.sleep(0.15)

        except requests.RequestException as error:
            print(f"Failed image {image_id}: {error}")

    print(f"\nFinished searching for '{keyword}'.")
    print(f"New images downloaded: {downloaded}")
    print(f"Existing images skipped: {skipped}")
    print(f"Saved in: {folder.resolve()}")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():
    if not API_KEY:
        print("Error: PIXABAY_API_KEY environment variable is not set.")
        print('Set it before running, e.g.: $env:PIXABAY_API_KEY="your_key"')
        return

    print("=" * 45)
    print("       PIXABAY IMAGE DOWNLOADER")
    print("=" * 45)
    print("Search for any type of photo.")
    print("Examples: pencil, prosthetic hand, robot")
    print("Enter 'q' to quit.")
    print("=" * 45)

    while True:
        try:
            keyword = input(
                "\nWhat do you want to search for? "
            ).strip()

            if keyword.lower() == "q":
                print("Exiting downloader. Goodbye!")
                break

            if not keyword:
                print("Please enter a search keyword.")
                continue

            try:
                count = int(
                    input("How many images do you want (1-200)? ")
                )
            except ValueError:
                print("Please enter a valid whole number.")
                continue

            if not 1 <= count <= 200:
                print("Please enter a number between 1 and 200.")
                continue

            download_images(keyword, count)

        except requests.RequestException as error:
            print(f"Request failed: {error}")

        except KeyboardInterrupt:
            print("\nStopped.")
            break


if __name__ == "__main__":
    main()
