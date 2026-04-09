import streamlit as st
import torch
from torch import nn
from torchvision import transforms
from PIL import Image

# 1. Definisikan Ulang Arsitektur Model (Harus sama persis dengan di Colab)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pooling = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.4) 
        
        self.linear = nn.Linear((128*16*16), 128)
        self.output = nn.Linear(128, 3) # 3 kelas: cat, dog, wild

    def forward(self, x):
        x = self.conv1(x)
        x = self.pooling(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.pooling(x)
        x = self.relu(x)
        
        x = self.conv3(x)
        x = self.pooling(x)
        x = self.relu(x)
        
        x = self.flatten(x)
        x = self.dropout(x) 
        x = self.linear(x)
        x = self.relu(x)    
        x = self.dropout(x) 
        x = self.output(x)
        return x

# 2. Setup Device, Load Model, dan Transformasi
device = torch.device('cpu') # Website berjalan menggunakan CPU
model = Net().to(device)

# Load weights yang sudah kamu download dari Colab
model.load_state_dict(torch.load('model_animal_classifier.pth', map_location=device))
model.eval() # Set model ke mode evaluasi/testing

# Transformasi gambar (harus sama seperti val_test_transform di Colab)
val_test_transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.ConvertImageDtype(torch.float)
])

# Label sesuai urutan abjad folder dataset (cat=0, dog=1, wild=2)
classes = ['Cat', 'Dog', 'Wild']

# 3. Buat Tampilan Website dengan Streamlit
st.title("🐾 Animal  Classifier")
st.write("Upload gambar wajah hewan (Kucing, Anjing, atau Hewan Liar) dan AI akan menebaknya!")

# Buat tombol upload file (hanya menerima jpg, jpeg, png)
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan gambar yang diupload ke layar
    image = Image.open(uploaded_file).convert('RGB')
    
    # PERBAIKAN: Menggunakan use_container_width agar warning kuning hilang
    st.image(image, caption='Gambar yang diupload', use_container_width=True)
    
    st.write("Menganalisis gambar...")
    
    # Proses gambar agar ukurannya sesuai dengan input model
    img_tensor = val_test_transform(image).unsqueeze(0).to(device)
    
    # Lakukan prediksi tanpa menghitung gradient (mempercepat proses)
    with torch.no_grad():
        output = model(img_tensor)
        predicted_idx = torch.argmax(output, axis=1).item()
        hasil_prediksi = classes[predicted_idx]
        
    # Tampilkan hasil akhir
    st.success(f"**Prediksi Model: {hasil_prediksi}**")