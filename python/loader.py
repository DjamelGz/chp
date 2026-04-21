import os
import re

def load_bbc(path):
    docs = []

    for root, dirs, files in os.walk(path):
        for file in files:
            file_path = os.path.join(root, file)

            try:
                with open(file_path, "r", encoding="latin-1") as f:
                    text = f.read().lower()
                    text = re.sub(r"[^a-z\s]", " ", text)
                    text = re.sub(r"\s+", " ", text)

                    if len(text.strip()) > 0:
                        docs.append(text)
            except:
                pass

    return docs