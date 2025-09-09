import gdown
import os

models = [
    ("1liWhbU36J1v7kSg12oAMTI-lYpvighTZ", "backend/models/brain_tumor_classifier_gray224.pth"),
    ("1rYy9G-wZZV6NnaRHRTJ1QFC_82WtV24o", "backend/models/checkpoint.pth"),
    ("1wSjIT5kDdb6X2z3MWLYON11PBW6cs_Cq", "backend/models/cnn_lstm_grayscale_best.pth")
]

for file_id, output in models:
    os.makedirs(os.path.dirname(output), exist_ok=True)
    
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading {output} from {url} ...")
    gdown.download(url, output, quiet=False)

print("All models downloaded successfully!")
