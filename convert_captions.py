from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_FILE = PROJECT_ROOT / "Flickr8k.token.txt"
OUTPUT_FILE = PROJECT_ROOT / "data" / "captions.txt"

def convert_captions():
    count = 0

    with open(SOURCE_FILE, "r", encoding="utf-8") as source:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

            for line in source:
                line = line.strip()

                if not line:
                    continue

                parts = line.split("\t", maxsplit=1)

                if len(parts) != 2:
                    continue

                image_id = parts[0]
                caption = parts[1]

                image_name = image_id.split("#")[0]

                output.write(f"{image_name}\t{caption}\n")
                count += 1

    print()
    print("========== CAPTION CONVERSION ==========")
    print(f"Captions converted: {count}")
    print(f"Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    convert_captions()
