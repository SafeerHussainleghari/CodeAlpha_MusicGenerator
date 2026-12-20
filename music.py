"""A two-layer recurrent network that predicts the next MIDI pitch."""
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parent
SCALE = [60,62,64,65,67,69,71,72,74,76,77,79]
K = len(SCALE)

def midi(notes, bpm=108):
    # Format 0, one track, 96 ticks per beat. Each eighth note lasts 48 ticks.
    events = bytearray(b'\x00\xff\x51\x03' + (60000000//bpm).to_bytes(3,'big'))
    for i, pitch in enumerate(notes):
        events.extend([0,144,pitch,96 if i%4==0 else 74,48,128,pitch,0])
    events.extend(b'\x00\xff\x2f\x00')
    return struct.pack('>4sIHHH4sI', b'MThd',6,0,1,96,b'MTrk',len(events))+events

def read_notes(path):
    """Read note-on events from our fixed-tempo, single-track corpus format."""
    data = path.read_bytes()
    if data[:22] != midi([])[:18]+struct.pack('>I',len(data)-22) or data[22:26]!=b'\x00\xffQ\x03':
        raise ValueError('Unexpected MIDI header')
    events = data[29:-4]
    if len(events)%8 or data[-4:]!=b'\x00\xff/\x00':
        raise ValueError('Incomplete track')
    notes=[]
    for i in range(0,len(events),8):
        e=events[i:i+8]
        if e[:2]!=bytes([0,144]) or e[4:]!=bytes([48,128,e[2],0]):
            raise ValueError('Expected one eighth note')
        notes.append(SCALE.index(e[2]))
    return notes

def corpus():
    # Original short scale-degree motifs. Vary register and phrase endings.
    motifs=['02454210','01243210','04243120','02467542','21024320','01354210',
            '42024654','01245420','02424564','45675420','43210240','02124310']
    folder=ROOT/'corpus'
    folder.mkdir(exist_ok=True)
    for i,m in enumerate(motifs):
        for shift in range(4):
            phrase=[int(c)+shift for c in m]
            answer=[int(c)+shift for c in motifs[(i+3)%len(motifs)]]
            seq=phrase+answer+phrase+answer[:4]+[4,2,1,0]
            (folder/f'{i:02}-{shift}.mid').write_bytes(midi([SCALE[n] for n in seq]))
    return np.array([read_notes(p) for p in sorted(folder.glob('*.mid'))])

def step(p,x,a,b):
    a=np.tanh(x@p['X']+a@p['A']+p['u'])
    b=np.tanh(a@p['H']+b@p['B']+p['v'])
    return a,b,b@p['Y']+p['w']

def softmax(z):
    exp=np.exp(z-z.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)

def train(epochs=150):
    rng=np.random.default_rng(7)
    data=corpus()
    n,t=data.shape
    h=32
    p={k:rng.normal(0,.15,shape) for k,shape in
       dict(X=(K,h),A=(h,h),H=(h,h),B=(h,h),Y=(h,K)).items()}
    p.update(u=np.zeros(h),v=np.zeros(h),w=np.zeros(K))
    m={k:0 for k in p}
    s=m.copy()
    eye=np.eye(K)
    for epoch in range(1,epochs+1):
        a=b=np.zeros((n,h))
        history=[]
        loss=0
        for i in range(t-1):
            x=eye[data[:,i]]
            old_a,old_b=a,b
            a,b,z=step(p,x,a,b)
            prob=softmax(z)
            target=eye[data[:,i+1]]
            loss-=np.sum(target*np.log(prob+1e-12))
            history.append((x,old_a,old_b,a,b,(prob-target)/(n*(t-1))))
        # Backpropagation through time across both recurrent layers.
        g={k:np.zeros_like(v) for k,v in p.items()}
        da=db=0
        for x,pa,pb,a,b,dz in reversed(history):
            g['Y']+=b.T@dz
            g['w']+=dz.sum(0)
            dv=(dz@p['Y'].T+db)*(1-b*b)
            du=(dv@p['H'].T+da)*(1-a*a)
            for name,left,right in [('X',x,du),('A',pa,du),('B',pb,dv),('H',a,dv)]:
                g[name]+=left.T@right
            g['u']+=du.sum(0)
            g['v']+=dv.sum(0)
            da,db=du@p['A'].T,dv@p['B'].T
        for k in p:
            grad=np.clip(g[k],-1,1)
            m[k]=.9*m[k]+.1*grad
            s[k]=.999*s[k]+.001*grad**2
            p[k]-=.01*(m[k]/(1-.9**epoch))/(np.sqrt(s[k]/(1-.999**epoch))+1e-8)
        if epoch==1 or epoch%30==0:
            print(epoch,round(loss/(n*(t-1)),4))
    np.savez(ROOT/'model.npz',**p)

def generate(seed,temperature,length):
    rng=np.random.default_rng(seed)
    with np.load(ROOT/'model.npz',allow_pickle=False) as model:
        p=dict(model)
    a=b=np.zeros_like(p['u'])
    idx=int(rng.integers(4))
    notes=[SCALE[idx]]
    for _ in range(length-1):
        a,b,z=step(p,np.eye(K)[idx],a,b)
        idx=int(rng.choice(K,p=softmax(z/temperature)))
        notes.append(SCALE[idx])
    return notes

if __name__=='__main__':
    train()
    (ROOT/'sample.mid').write_bytes(midi(generate(42,1.25,32)))
