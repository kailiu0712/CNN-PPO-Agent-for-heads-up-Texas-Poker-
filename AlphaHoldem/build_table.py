"""Build a standalone offline HTML game with the exact float32 actor tensors."""
import base64
import json
from pathlib import Path
import torch

BOT = {
    'river': ('River 256','study/main/256.pt','#ea995b','Replay checkpoint 256. The strongest all-round candidate in our earlier local tests.'),
    'average': ('River Avg','river_trials/River256_avg.pt','#a8c07a','Equal-weight average of five late checkpoints from each of eight River 256 training runs.'),
    'mix': ('Mosaic','improvement/diverse_481/128.pt','#62b2da','Started from imitation, then faced historical policies, its teacher and randomized shoves.'),
    'post': ('Pivot','improvement/post_481/128.pt','#e79096','Imitation plus self-play with chip limits measured after each action.'),
    'surge': ('Surge 512','study/main/512.pt','#c78cd8','Later replay checkpoint. Reraises a minimum open more often than River 256.'),
    'anchor': ('Anchor','scale/wide_extended/last.pt','#62c7b5','The wider pressure-trained checkpoint used to benchmark the replay agents.'),
    'hybrid': ('Hybrid','hybrid/best.pt','#e9c469','The original imitation policy after 60 rounds of historical self-play.'),
    'study': ('Apprentice','warm.pt','#8dbaf0','The imitation-only model trained from historical Slumbot actions.')
}
folder = Path(__file__).resolve().parent

def build():
    models = {}
    for key,(name,path,tone,bio) in BOT.items():
        state = torch.load(folder/path,weights_only=True,map_location='cpu')
        weights = torch.cat([v.flatten() for k,v in state.items() if not k.startswith('critic.')])
        models[key] = dict(name=name,tone=tone,bio=bio,width=state['actor.weight'].shape[1]//64,
                           weights=base64.b64encode(weights.numpy().astype('<f4').tobytes()).decode())
    root = folder/'table'
    text = (root/'layout.html').read_text(encoding='utf8')
    for key,filename in [('STYLE','style.css'),('ENGINE','engine.js'),('UI','ui.js')]:
        text = text.replace('/*'+key+'*/',(root/filename).read_text(encoding='utf8'))
    (folder/'RiverRoom.html').write_text(text.replace('/*MODELS*/',json.dumps(models)),encoding='utf8')


if __name__=='__main__':
    build()
