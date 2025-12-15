import io
import torch
from fastapi import FastAPI , HTTPException, File, UploadFile
import uvicorn
from torchaudio import transforms
import torch.nn.functional as F
import torch.nn as nn
import soundfile as sf

class CheckAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
      nn.Conv2d(1,16, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.Conv2d(16,32, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),
      nn.AdaptiveAvgPool2d((8,8))
    )
    self.second = nn.Sequential(
      nn.Flatten(),
      nn.Linear(32*8*8, 128),
      nn.ReLU(),
      nn.Linear(128,10)
    )
  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.MelSpectrogram(
    sample_rate=22050,
    n_mels=64
)

max_len = 500
genres = torch.load('ganres.pth')
index_to_label = {ind: lab  for ind, lab in enumerate(genres)}
model = CheckAudio()
model.load_state_dict(torch.load('model_gtzan.pth' , map_location=device))
model.to(device)

def change_audio(waveform , sr):
    if sr != 22050:
      resample = transforms.Resample(orig_freq=sr, new_freq=22050)
      waveform = resample(waveform)


    spec = transform(waveform).squeeze(0)
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)

    if spec.shape[1] > max_len:
      spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
      count_len =  max_len - spec.shape[1]
      spec = F.pad(spec, (0, count_len))
    return spec

genre_app = FastAPI()

@genre_app.post('/predict/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await  file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Пустой Файл')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf)
        if wf.ndim == 1:
            wf = wf.unsqueeze(0)
        else:
            wf = wf.permute(1, 0)

        spec = change_audio(wf, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = genres[pred_ind]

        return {f'Индекс: {pred_ind}, Жанр: {pred_class}'}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == '__main__':
    uvicorn.run(genre_app, host='127.0.0.1', port=8000)