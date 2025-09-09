import torch
import numpy as np
from torchvision import transforms
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
import os
import shutil

app = FastAPI(title="Brain Tumor Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN_LSTM(torch.nn.Module):
    def __init__(self, hidden_size=128, num_layers=1):
        super().__init__()

        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1,32,3,padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32,64,3,padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64,128,3,padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(), torch.nn.MaxPool2d(2)
        )
        self.lstm = torch.nn.LSTM(input_size=128, hidden_size=hidden_size, num_layers=num_layers,
                                  batch_first=True, dropout=0.5)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(hidden_size,64), torch.nn.ReLU(), torch.nn.Dropout(0.5),
            torch.nn.Linear(64,1), torch.nn.Sigmoid()
        )
    def forward(self,x):
        b = x.size(0)
        x = self.cnn(x)
        x = x.permute(0,2,3,1).contiguous().view(b,-1,128)
        lstm_out,_ = self.lstm(x)
        out = lstm_out[:,-1,:]
        return self.fc(out)

class BrainTumorCNN(torch.nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2,2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2,2),
            torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2,2)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(128*28*28, 128), torch.nn.ReLU(), torch.nn.Dropout(0.5),
            torch.nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

class Swish(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class DoubleConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.DoubleConv = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            torch.nn.BatchNorm2d(out_channels), Swish(),
            torch.nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            torch.nn.BatchNorm2d(out_channels), Swish()
        )
    def forward(self, x):
        return self.DoubleConv(x)

class UNet(torch.nn.Module):
    def __init__(self, in_channels=1, num_classes=1, model_channels=[64,128,256,512,1024]):
        super().__init__()
        self.downs, self.ups = torch.nn.ModuleList(), torch.nn.ModuleList()
        self.max_pool = torch.nn.MaxPool2d(2,2)
        for n in model_channels:
            self.downs.append(DoubleConv(n//2 if n!=64 else in_channels, n))
            if n != model_channels[-1]: self.downs.append(self.max_pool)
            if n != model_channels[0]:
                self.ups.append(DoubleConv(n, n//2))
                self.ups.append(torch.nn.ConvTranspose2d(n, n//2, 2,2))
        self.final_conv = torch.nn.Conv2d(model_channels[0], num_classes, 1)
    def forward(self,x):
        out, connections = x, []
        for i, part in enumerate(self.downs):
            out = part(out)
            if i%2==0 and i<len(self.downs)-1: connections.append(out)
        k = len(connections)-1
        for i, part in enumerate(reversed(self.ups)):
            if i%2==0:
                out = part(out)
                out = torch.cat((out, connections[k]), dim=1)
                k -= 1
            else:
                out = part(out)
        return torch.sigmoid(self.final_conv(out))

binary_model = CNN_LSTM().to(device)
binary_model.load_state_dict(torch.load(r"E:\GCP_deployment\backend\models\cnn_lstm_grayscale_best.pth", map_location=device))
binary_model.eval()

multiclass_model = BrainTumorCNN().to(device)
multiclass_model.load_state_dict(torch.load(r"E:\GCP_deployment\backend\models\brain_tumor_classifier_gray224.pth", map_location=device))
multiclass_model.eval()

seg_model = UNet().to(device)
checkpoint = torch.load(r"E:\GCP_deployment\backend\models\checkpoint.pth", map_location=device)
seg_model.load_state_dict(checkpoint['model_state_dict'])
seg_model.eval()

binary_transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor(), transforms.Normalize([0.5],[0.5])])
multi_transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([0.5],[0.5])])
tumor_classes = ["Glioma", "Meningioma", "Pituitary"]

def predict_image(img, patient_id="Unknown"):
    img_gray = img.convert("L")
    # Binary prediction
    img_binary = binary_transform(img_gray).unsqueeze(0).to(device)
    with torch.no_grad():
        binary_pred = (binary_model(img_binary) > 0.5).int().item()
    # Overlay paths
    overlay_path = f"overlay_{patient_id}.png"
    orig_path = f"original_{patient_id}.png"
    img_gray.convert("RGB").save(orig_path)
    if binary_pred == 0:
        result_text = "No Tumor Detected"
        overlay = img_gray.convert("RGB")
        overlay.save(overlay_path)
    else:
        img_multi = multi_transform(img_gray).unsqueeze(0).to(device)
        with torch.no_grad():
            multi_pred = torch.argmax(multiclass_model(img_multi), dim=1).item()
            tumor_type = tumor_classes[multi_pred]
        result_text = f"Tumor Detected → {tumor_type}"


        # Segmentation
        with torch.no_grad():
            mask = seg_model(img_multi).squeeze().cpu().numpy()
        mask_img = Image.fromarray((mask*255).astype(np.uint8)).resize(img_gray.size)
        overlay = Image.blend(img_gray.convert("RGB"), ImageOps.colorize(mask_img, "black","red"), alpha=0.5)
        overlay.save(overlay_path)



    # Build PDF
    pdf_path = f"report_{patient_id}.pdf"  
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []
    elements.append(Paragraph("Brain Tumor Detection Report", styles["Title"]))
    elements.append(Spacer(1,20))
    elements.append(Paragraph(f"Patient Name: {patient_id}", styles["Normal"]))
    elements.append(Paragraph(f"Prediction: {result_text}", styles["Normal"]))
    elements.append(Spacer(1,20))
    elements.append(Paragraph("Original MRI", styles["Heading3"]))
    elements.append(RLImage(orig_path, width=300, height=300))
    elements.append(Spacer(1,10))
    elements.append(Paragraph("Tumor Overlay", styles["Heading3"]))
    elements.append(RLImage(overlay_path, width=300, height=300))
    doc.build(elements)
    os.remove(orig_path)
    return result_text, overlay_path, pdf_path

# ----------------- API Routes -----------------
@app.post("/predict/")
async def predict(file: UploadFile = File(...), patient_id: str = Form("Unknown")):
    temp_path = f"temp_{patient_id}.png"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    img = Image.open(temp_path).convert("RGB")
    result_text, overlay_path, pdf_path = predict_image(img, patient_id)
    os.remove(temp_path)
    response = {
        "prediction": result_text,
        "pdf_report": pdf_path,
        "overlay_image": overlay_path
    }
    return JSONResponse(response)

@app.get("/download/{filename}")
async def download_file(filename: str):
    if os.path.exists(filename):
        return FileResponse(filename)
    return JSONResponse({"error": "File not found"}, status_code=404)