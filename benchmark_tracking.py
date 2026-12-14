"""Benchmark CPU sur la fin du match local et trois clips de validation SportsMOT."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from ultralytics import YOLO
from trajectory_context import correct_forecast

CLIPS = ('v_2QhNRucNC7E_c017', 'v_G-vNjfx1GGc_c004', 'v_ITo3sCnpw_k_c007')
WEIGHTS = Path('model/trajectory_lstm_sportsmot_finetuned.pt')


class Forecast(nn.Module):
    def __init__(self, ck):
        super().__init__()
        h = ck['hidden_size']
        self.lstm = nn.LSTM(2, h, ck['num_layers'], batch_first=True)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(ck['dropout']),
                                  nn.Linear(h, ck['pred_steps']*2))
        self.load_state_dict(ck['model_state'])
        self.eval()

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).reshape(len(x), -1, 2)


def frames(name, first, last):
    if name == 'local':
        cap = cv2.VideoCapture('data/raw/match.mp4')
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first-1)
            for idx in range(first, last+1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Frame locale absente {idx}')
                yield idx, image
        finally:
            cap.release()
    else:
        for idx in range(first, last+1):
            image = cv2.imread(f'data/external/sportsmot/val/{name}/img1/{idx:06}.jpg')
            if image is None:
                raise FileNotFoundError(f'{name} frame {idx}')
            yield idx, image


def labels(name):
    if name == 'local':
        df = pd.read_csv('data/match_ground_truth.csv')
        return df.set_index(['frame_idx','player_id'])[['x_foot_px','y_foot_px']]
    df = pd.read_csv(f'data/external/sportsmot/val/{name}/gt/gt.txt', header=None)
    df['x'] = df[2] + df[4]/2
    df['y'] = df[3] + df[5]
    return df.set_index([0,1])[['x','y']]


def evaluate(name, first, last, model, ck, params):
    detector = YOLO('model/football_yolo11m_best.pt')
    classes = [i for i,n in detector.names.items() if n in ('player','goalkeeper')]
    tracks = []
    for idx, image in frames(name, first, last):
        scale = np.array(image.shape[1::-1])
        boxes = detector.track(image, persist=True, tracker='bytetrack.yaml', classes=classes,
                               imgsz=640, conf=.25, verbose=False, device='cpu')[0].boxes
        if boxes.id is not None:
            for tid,(x,_,r,b) in zip(boxes.id.int().tolist(), boxes.xyxy.tolist()):
                tracks.append((idx,tid,(x+r)/2,b))
    ids = sorted({t[1] for t in tracks})
    pos = np.full((last-first+1,len(ids),2), np.nan)
    for idx,tid,x,y in tracks:
        pos[idx-first,ids.index(tid)] = (x,y)/scale
    gt = labels(name)
    seq, steps = ck['seq_len'],ck['pred_steps']
    errors = [[],[],[]]
    eligible = 0
    for t in range(seq,len(pos)-steps):
        idx = first+t
        truth = gt.loc[idx:idx+steps].unstack().reindex(range(idx,idx+steps+1))
        future = np.stack([truth[col].values for col in gt.columns],axis=-1)
        eligible += np.isfinite(future).all(axis=(0,2)).sum()
        observed = np.flatnonzero(np.isfinite(pos[t]).all(1))
        present = np.flatnonzero(np.isfinite(future[0]).all(1))
        dist = cdist(pos[t,observed]*scale, future[0,present])
        gate = 25*scale[0]/1920
        a,b = linear_sum_assignment(np.where(dist<=gate,dist,1e7))
        history = pos[t-seq:t+1]
        keep = ((dist[a,b]<=gate) & np.isfinite(history[:,observed[a]]).all(axis=(0,2))
                & np.isfinite(future[:,present[b]]).all(axis=(0,2)))
        selected = observed[a[keep]]
        if not len(selected):
            continue
        target = future[1:,present[b[keep]]].transpose(1,0,2)
        moves = np.diff(history[:,selected],axis=0).transpose(1,0,2)
        vel = moves[:,-ck['baseline_window']:].mean(1)
        base = history[-1,selected,None] + vel[:,None]*np.arange(1,steps+1)[None,:,None]
        x = torch.as_tensor((moves-ck['input_mean'])/ck['input_std'],dtype=torch.float32)
        pred = base + model(x).numpy()*ck['residual_std'] + ck['residual_mean']
        for store,p in zip(errors,[base,pred,correct_forecast(history,selected,pred,params)]):
            store.extend(np.linalg.norm(p*scale-target,axis=-1))
    rows = []
    for label,err in zip(('Vitesse constante','LSTM','LSTM + contexte'),errors):
        arr = np.asarray(err).reshape(-1,steps)
        rows.append(dict(clip=name,model=label,eligible=eligible,windows=len(arr),
                         coverage=len(arr)/eligible if eligible else np.nan,
                         ade=arr.mean() if len(arr) else np.nan,
                         fde=arr[:,-1].mean() if len(arr) else np.nan))
    return rows


if __name__ == '__main__':
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    ck = torch.load(WEIGHTS,map_location='cpu',weights_only=False)
    model = Forecast(ck)
    rows = []
    with np.load(WEIGHTS.with_suffix('.context.npz')) as params, torch.inference_mode():
        for name in ('local', *CLIPS):
            result = evaluate(name, *( (601,750) if name=='local' else (1,64)), model, ck, params)
            print(pd.DataFrame(result).to_string(index=False),flush=True)
            rows.extend(result)
    output = Path('data/outputs/tracking_forecast_benchmark.csv')
    output.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(output,index=False)
