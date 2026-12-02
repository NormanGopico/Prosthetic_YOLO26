"""Shared class lists, paths and label names for the thesis dataset tools.

Fine labels (fork, spoon, tablet, ...) are kept on disk and merged into the 10
thesis classes only at export time, so changing the list needs no relabelling.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(ROOT)
DATA = os.path.join(ROOT, "dataset_thesis")
ANN_DIR = os.path.join(DATA, "annotations")

# Default class order used by dataset export and the live mock controls.
CLASSES = ["key", "wallet", "bottle", "can", "book",
           "smartphone", "utensil", "pencil", "apple", "bath_pouf"]

# fine label -> thesis class. None = hard negative (kept as background, no box exported).
FINE_TO_CLASS = {
    "key": "key", "wallet": "wallet", "bottle": "bottle", "can": "can", "book": "book",
    "phone": "smartphone", "tablet": "smartphone", "smartphone": "smartphone",
    "fork": "utensil", "spoon": "utensil", "utensil": "utensil",
    "pencil": "pencil", "apple": "apple", "bath_pouf": "bath_pouf",
    # hard negatives
    "orange": None, "peach": None, "pen": None, "remote": None, "mug": None,
    "handbag": None, "knife": None, "ball": None, "plush": None,
    "kitchen_sponge": None, "scrunchie": None, "spray_can": None,
}

# Open Images display name -> fine label
OIV_FINE = {
    "Bottle": "bottle", "Tin can": "can", "Book": "book", "Mobile phone": "phone",
    "Tablet computer": "tablet", "Fork": "fork", "Spoon": "spoon", "Apple": "apple",
    "Orange": "orange", "Peach": "peach", "Pen": "pen", "Remote control": "remote",
    "Mug": "mug", "Handbag": "handbag", "Ball": "ball", "Teddy bear": "plush",
}

# LVIS category name (first part) -> fine label
LVIS_FINE = {
    "key": "key", "wallet": "wallet", "pencil": "pencil",
    "bottle": "bottle", "beer_bottle": "bottle", "water_bottle": "bottle", "wine_bottle": "bottle",
    "can": "can", "beer_can": "can",
    "book": "book", "hardback_book": "book", "paperback_book": "book",
    "cellular_telephone": "phone",
    "fork": "fork", "spoon": "spoon", "soupspoon": "spoon", "wooden_spoon": "spoon",
    "apple": "apple",
    "orange_(fruit)": "orange", "peach": "peach", "pen": "pen", "remote_control": "remote",
    "mug": "mug", "handbag": "handbag", "aerosol_can": "spray_can", "sponge": "kitchen_sponge",
}
