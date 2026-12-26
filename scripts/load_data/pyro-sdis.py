import os
from datasets import load_dataset

# Define paths
REPO_ID = "pyronear/pyro-sdis"
OUTPUT_DIR = "../../data/pyro-sdis"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
LABEL_DIR = IMAGE_DIR.replace("images", "labels")

# Create the directory structure
for split in ["train", "val"]:
    os.makedirs(os.path.join(IMAGE_DIR, split), exist_ok=True)
    os.makedirs(os.path.join(LABEL_DIR, split), exist_ok=True)

# Load the dataset from the Hugging Face Hub
dataset = load_dataset(REPO_ID)

def save_ultralytics_format(dataset_split, split):
    """
    Save a dataset split into the Ultralytics format.
    Args:
        dataset_split: The dataset split (e.g., dataset["train"])
        split: "train" or "val"
    """
    for example in dataset_split:
        # Save the image to the appropriate folder
        image = example["image"]  # PIL.Image.Image
        image_name = example["image_name"]  # Original file name
        output_image_path = os.path.join(IMAGE_DIR, split, image_name)

        # Save the image object to disk
        image.save(output_image_path)

        # Save label
        annotations = example["annotations"]
        label_name = image_name.replace(".jpg", ".txt").replace(".png", ".txt")
        output_label_path = os.path.join(LABEL_DIR, split, label_name)
        
        with open(output_label_path, "w") as label_file:
            label_file.write(annotations)

# Save train and validation splits
save_ultralytics_format(dataset["train"], "train")
save_ultralytics_format(dataset["val"], "val")

print("Dataset exported to Ultralytics format.")
