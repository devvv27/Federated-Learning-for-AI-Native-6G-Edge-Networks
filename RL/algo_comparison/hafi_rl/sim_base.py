"""HAFI-FL simulator, copied verbatim from RL/communication/*/ (Worklet sections 1-6).

Do not edit the copied functions: tests check that this module reproduces the notebooks.
Only the module header (imports, constants, dataset loading) was written for the package.
"""
import os, glob, gzip, struct, time, math, json, copy, random
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score

SEED=42
DATA_ROOT_CANDIDATES=['/kaggle/input/datasets','/kaggle/input']
AG_NEWS_SVD_DIM=256

CFG={
 'num_clients':20,'edge_clusters':4,'rounds':40,'local_epochs':1,'batch_size':64,'lr':0.20,'hidden':64,
 'alpha':0.18,'dropout_range':(0.20,0.30),'deadline_ms':1000.0,
 'bandwidth_mbps':(5.0,20.0),'latency_ms':(20.0,120.0),
 'edge_bandwidth_mbps':(10.0,40.0),'edge_latency_ms':(10.0,60.0),
 'edge_processing_ms':5.0,'edge_wait_fraction':0.65,'edge_quorum_fraction':0.50,'edge_wait_guard_ms':5.0,
 'topk_fraction':0.10,'fedprox_mu':0.05,'target_accuracy':0.80,'train_limit':15000,'test_limit':3000,
 'hafi_reputation':True,'reputation_power':4.0,'hafi_reputation_reference':'leave_one_out_median',
 'hafi_cloud_weight_mode':'mass',
 'personalization_mix':0.50,'personalization_mode':'FedPer','client_noise_fraction':0.0,'client_noise_rate':1.0,
 'class_weighted_local_loss':False,
}


STRESS_SCENARIOS={
 'Nominal':{
    'bandwidth_mbps':(5.0,20.0),'latency_ms':(20.0,120.0),'deadline_ms':1000.0,
    'edge_bandwidth_mbps':(10.0,40.0),'edge_latency_ms':(10.0,60.0)
 },
 'Moderate':{
    'bandwidth_mbps':(2.0,10.0),'latency_ms':(30.0,150.0),'deadline_ms':350.0,
    'edge_bandwidth_mbps':(5.0,20.0),'edge_latency_ms':(20.0,100.0)
 },
 'Congested':{
    'bandwidth_mbps':(0.5,5.0),'latency_ms':(50.0,200.0),'deadline_ms':150.0,
    'edge_bandwidth_mbps':(1.0,8.0),'edge_latency_ms':(30.0,150.0)
 }
}


def _find_file(root,names):
    if not os.path.isdir(root): raise FileNotFoundError(f'Dataset folder not found: {root}')
    lower={n.lower() for n in names}
    for n in names:
        p=os.path.join(root,n)
        if os.path.isfile(p): return p
    for p in glob.glob(os.path.join(root,'**','*'),recursive=True):
        if os.path.isfile(p) and os.path.basename(p).lower() in lower: return p
    raise FileNotFoundError(f'Could not find {names} under {root}')

def _find_dataset_root(slug,marker_sets):
    candidates=[]
    for base in DATA_ROOT_CANDIDATES:
        candidates += [os.path.join(base,slug),os.path.join(base,slug.split('/')[-1])]
    for p in candidates:
        if os.path.isdir(p): return p
    for base in DATA_ROOT_CANDIDATES:
        if not os.path.isdir(base): continue
        for root,_,files in os.walk(base):
            low={f.lower() for f in files}
            if any(all(m.lower() in low for m in markers) for markers in marker_sets): return root
    return None

def read_idx(path):
    opener=gzip.open if path.endswith('.gz') else open
    with opener(path,'rb') as f:
        magic=struct.unpack('>I',f.read(4))[0]
        if magic==2051:
            n,rows,cols=struct.unpack('>III',f.read(12)); return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,rows,cols)
        if magic==2049:
            n=struct.unpack('>I',f.read(4))[0]; return np.frombuffer(f.read(),dtype=np.uint8)[:n]
        raise ValueError(f'Unknown IDX magic number {magic}: {path}')

def _limit_xy(Xtr,ytr,Xte,yte,train_limit,test_limit):
    rng=np.random.default_rng(SEED)
    if train_limit and len(ytr)>train_limit:
        idx=rng.permutation(len(ytr))[:train_limit]; Xtr,ytr=Xtr[idx],ytr[idx]
    if test_limit and len(yte)>test_limit:
        idx=rng.permutation(len(yte))[:test_limit]; Xte,yte=Xte[idx],yte[idx]
    Xtr=np.asarray(Xtr); Xte=np.asarray(Xte)
    if Xtr.dtype.kind in 'ui' and Xtr.max()>2:
        Xtr=Xtr.astype(np.float32)/255.0; Xte=Xte.astype(np.float32)/255.0
    else: Xtr=Xtr.astype(np.float32); Xte=Xte.astype(np.float32)
    return Xtr,np.asarray(ytr,np.int64),Xte,np.asarray(yte,np.int64)

def load_mnist(root,limit=15000,test_limit=3000):
    Xtr,ytr=read_idx(_find_file(root,['train-images-idx3-ubyte','train-images-idx3-ubyte.gz'])),read_idx(_find_file(root,['train-labels-idx1-ubyte','train-labels-idx1-ubyte.gz']))
    Xte,yte=read_idx(_find_file(root,['t10k-images-idx3-ubyte','t10k-images-idx3-ubyte.gz'])),read_idx(_find_file(root,['t10k-labels-idx1-ubyte','t10k-labels-idx1-ubyte.gz']))
    return _limit_xy(Xtr.reshape(len(Xtr),-1),ytr,Xte.reshape(len(Xte),-1),yte,limit,test_limit)

def load_fashion(root,limit=15000,test_limit=3000):
    csv_train=glob.glob(os.path.join(root,'**','*train*.csv'),recursive=True); csv_test=glob.glob(os.path.join(root,'**','*test*.csv'),recursive=True)
    if csv_train and csv_test:
        tr,te=pd.read_csv(csv_train[0]),pd.read_csv(csv_test[0])
        if tr.shape[1]==785:
            ytr,Xtr=tr.iloc[:,0].to_numpy(),tr.iloc[:,1:].to_numpy(); yte,Xte=te.iloc[:,0].to_numpy(),te.iloc[:,1:].to_numpy()
        else:
            label_col='label' if 'label' in tr.columns else tr.columns[0]
            ytr,Xtr=tr[label_col].to_numpy(),tr.drop(columns=[label_col]).to_numpy(); yte,Xte=te[label_col].to_numpy(),te.drop(columns=[label_col]).to_numpy()
        return _limit_xy(Xtr,ytr,Xte,yte,limit,test_limit)
    return load_mnist(root,limit,test_limit)

def load_ecg(root,limit=12000,test_limit=3000):
    tr=pd.read_csv(_find_file(root,['mitbih_train.csv']),header=None); te=pd.read_csv(_find_file(root,['mitbih_test.csv']),header=None)
    Xtr,ytr=tr.iloc[:,:-1].to_numpy(np.float32),tr.iloc[:,-1].to_numpy(np.int64); Xte,yte=te.iloc[:,:-1].to_numpy(np.float32),te.iloc[:,-1].to_numpy(np.int64)
    Xtr,ytr,Xte,yte=_limit_xy(Xtr,ytr,Xte,yte,limit,test_limit); mu=Xtr.mean(0,keepdims=True); sigma=Xtr.std(0,keepdims=True)+1e-6
    return ((Xtr-mu)/sigma).astype(np.float32),ytr,((Xte-mu)/sigma).astype(np.float32),yte

def load_ag_news(root,limit=12000,test_limit=3000):
    tr=pd.read_csv(_find_file(root,['train.csv'])); te=pd.read_csv(_find_file(root,['test.csv']))
    def parse(df):
        cols={str(c).strip().lower():c for c in df.columns}; label_col=cols.get('class index') or cols.get('label') or cols.get('class') or df.columns[0]
        text_cols=[c for c in df.columns if c!=label_col]; text=df[text_cols].fillna('').astype(str).agg(' '.join,axis=1).to_numpy(); y=df[label_col].astype(int).to_numpy()
        if y.min()==1: y=y-1
        return text,y
    tr_text,ytr=parse(tr); te_text,yte=parse(te)
    rng=np.random.default_rng(SEED)
    if limit and len(ytr)>limit:
        idx=rng.permutation(len(ytr))[:limit]; tr_text,ytr=tr_text[idx],ytr[idx]
    if test_limit and len(yte)>test_limit:
        idx=rng.permutation(len(yte))[:test_limit]; te_text,yte=te_text[idx],yte[idx]
    vec=TfidfVectorizer(max_features=4000,ngram_range=(1,2),min_df=2,sublinear_tf=True,norm='l2',dtype=np.float32)
    Xtr_sparse=vec.fit_transform(tr_text); Xte_sparse=vec.transform(te_text)
    n_comp=min(AG_NEWS_SVD_DIM,Xtr_sparse.shape[1]-1); svd=TruncatedSVD(n_components=n_comp,random_state=SEED)
    Xtr=svd.fit_transform(Xtr_sparse).astype(np.float32); Xte=svd.transform(Xte_sparse).astype(np.float32)
    return Xtr,np.asarray(ytr,np.int64),Xte,np.asarray(yte,np.int64)




def entropy(counts):
    p=np.asarray(list(counts.values()),dtype=float)
    p=p/max(p.sum(),1.0); p=p[p>0]
    return float(-(p*np.log2(p)).sum())

def dirichlet_partition(y,n_clients,alpha,rng,min_size=40):
    y=np.asarray(y)
    for _ in range(100):
        parts=[[] for _ in range(n_clients)]
        for c in np.unique(y):
            idx=np.where(y==c)[0].copy(); rng.shuffle(idx)
            probs=rng.dirichlet(np.full(n_clients,alpha))
            cuts=(np.cumsum(probs)*len(idx)).astype(int)[:-1]
            for cid,chunk in enumerate(np.split(idx,cuts)): parts[cid].extend(chunk.tolist())
        if min(len(p) for p in parts)>=min_size:
            return [np.asarray(p,dtype=np.int64) for p in parts]
    return [np.asarray(p,dtype=np.int64) for p in parts]

def make_clients(X,y,n_clients,alpha,seed,client_noise_fraction=0.0,client_noise_rate=1.0):
    idxs=dirichlet_partition(y,n_clients,alpha,np.random.default_rng(seed),min_size=40)
    out=[]; rng_bad=np.random.default_rng(seed+777777)
    n_bad=int(round(n_clients*client_noise_fraction))
    bad_ids=set(rng_bad.choice(n_clients,n_bad,replace=False).tolist()) if n_bad>0 else set()
    n_classes=int(np.max(y)+1)
    for cid,idx in enumerate(idxs):
        rng=np.random.default_rng(seed+cid); idx=idx.copy(); rng.shuffle(idx)
        cut=max(1,int(.8*len(idx))); tr,va=idx[:cut],idx[cut:]
        if len(va)==0: va=idx[:1]
        train_y=np.asarray(y[tr],dtype=np.int64).copy(); corrupted=(cid in bad_ids)
        if corrupted and len(train_y):
            mask=rng.random(len(train_y))<client_noise_rate
            shifts=rng.integers(1,max(n_classes,2),size=len(train_y))
            train_y[mask]=(train_y[mask]+shifts[mask])%n_classes
        counts=Counter(y[idx].tolist())
        out.append({'id':cid,'train_x':X[tr],'train_y':train_y,'val_x':X[va],'val_y':y[va],
                    'size':len(tr),'label_counts':dict(counts),'entropy':entropy(counts),'is_corrupted':corrupted})
    return out

def make_schedule(n_clients,rounds,dropout_range,seed):
    rng=np.random.default_rng(seed); out=[]
    for r in range(rounds):
        p=rng.uniform(*dropout_range); k=min(max(int(round(n_clients*p)),0),n_clients-1)
        active=list(range(n_clients)) if k==0 else sorted(rng.choice(n_clients,n_clients-k,replace=False).tolist())
        out.append({'round':r+1,'active':active,'dropout_rate':1-len(active)/n_clients})
    return out

def client_edges(clients_or_n,n_edges,seed=0):
    if isinstance(clients_or_n,int):
        n_clients=clients_or_n; rng=np.random.default_rng(seed); perm=rng.permutation(n_clients)
        return {int(cid):int(i%n_edges) for i,cid in enumerate(perm)}
    clients=clients_or_n; rng=np.random.default_rng(seed)
    # Mass-balanced placement with random tie-breaking.
    order=list(range(len(clients))); rng.shuffle(order)
    order.sort(key=lambda cid:clients[cid].get('size',1),reverse=True)
    edge_mass=[0.0]*n_edges; mapping={}
    for cid in order:
        eid=int(np.argmin(edge_mass)); mapping[int(cid)]=eid; edge_mass[eid]+=clients[cid].get('size',1)
    return mapping

def make_class_weights(y,clip=(0.25,4.0)):
    counts=np.bincount(np.asarray(y,dtype=np.int64)); total=max(len(y),1); k=max(len(counts),1)
    weights=np.asarray([total/(k*max(int(n),1)) for n in counts],dtype=np.float32)
    weights=np.clip(weights,clip[0],clip[1]); weights*=len(weights)/max(weights.sum(),1e-12)
    return weights.astype(np.float32)

def build_partition_audit(seed=11):
    rows=[]
    for d in ['MNIST','Fashion-MNIST','ECG','AG-News']:
        Xtr,ytr,_,_=DATASETS[d]; clients=make_clients(Xtr,ytr,CFG['num_clients'],CFG['alpha'],seed)
        for c in clients:
            row={'dataset':d,'client':c['id'],'train_size':c['size'],'val_size':len(c['val_y']),
                 'label_entropy':c['entropy'],'is_corrupted':c['is_corrupted']}
            for cls in sorted(np.unique(ytr)): row[f'class_{cls}_count']=c['label_counts'].get(int(cls),0)
            rows.append(row)
    return pd.DataFrame(rows)



def init_model(input_dim,classes,hidden=64,seed=0):
    rng=np.random.default_rng(seed)
    return {'W1':rng.normal(0,np.sqrt(2/input_dim),(input_dim,hidden)).astype(np.float32),
            'b1':np.zeros(hidden,np.float32),'W2':rng.normal(0,np.sqrt(2/hidden),(hidden,classes)).astype(np.float32),
            'b2':np.zeros(classes,np.float32)}

def clone(m): return {k:v.copy() for k,v in m.items()}
def param_count(m): return sum(v.size for v in m.values())
def softmax(z): z=z-z.max(axis=1,keepdims=True); e=np.exp(z); return e/e.sum(axis=1,keepdims=True)
def forward(m,X): h0=X@m['W1']+m['b1']; h=np.maximum(h0,0); return h@m['W2']+m['b2'],h,h0

def predict_model(m,X):
    out=[]
    for s in range(0,len(X),512): out.extend(softmax(forward(m,X[s:s+512])[0]).argmax(1).tolist())
    return np.asarray(out,np.int64)

def evaluate(m,X,y):
    pred=predict_model(m,X); loss=0.0
    for s in range(0,len(y),512):
        p=softmax(forward(m,X[s:s+512])[0]); yb=y[s:s+512]
        loss+=-np.log(p[np.arange(len(yb)),yb]+1e-12).sum()
    return loss/max(len(y),1),float((pred==y).mean())

def classification_metrics(m,X,y):
    pred=predict_model(m,X); cm=confusion_matrix(y,pred,labels=sorted(np.unique(y)))
    rec=np.diag(cm)/np.maximum(cm.sum(axis=1),1)
    return {'accuracy':float((pred==y).mean()),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'min_class_recall':float(rec.min()),'pred':pred}

def add_models(models,weights):
    if not models:return None
    w=np.asarray(weights,dtype=float); w=w/w.sum() if w.sum()>0 else np.ones(len(w))/len(w)
    out={k:np.zeros_like(models[0][k]) for k in models[0]}
    for m,a in zip(models,w):
        for k in out: out[k]+=a*m[k]
    return out

def add_deltas(*ds): return {k:sum(d[k] for d in ds) for k in ds[0]}
def neg_delta(d): return {k:-v for k,v in d.items()}
def delta(local,base): return {k:local[k]-base[k] for k in base}
def apply_delta(m,d): return {k:m[k]+d[k] for k in m}
def blend_models(a,b,weight_b): return {k:(1-weight_b)*a[k]+weight_b*b[k] for k in a}

def cosine_models(a,b,keys=None):
    keys=list(keys) if keys is not None else list(a.keys())
    num=sum(float(np.sum(a[k]*b[k])) for k in keys)
    na=math.sqrt(sum(float(np.sum(a[k]*a[k])) for k in keys)); nb=math.sqrt(sum(float(np.sum(b[k]*b[k])) for k in keys))
    return 0.0 if na<1e-12 or nb<1e-12 else num/(na*nb)

def coordinate_median(models,keys=None):
    keys=list(keys) if keys is not None else list(models[0].keys())
    return {k:np.median(np.stack([m[k] for m in models],axis=0),axis=0).astype(np.float32) for k in keys}

def leave_one_out_reference(updates,index,fallback=None,keys=None):
    others=[u for j,u in enumerate(updates) if j!=index]
    if others: return coordinate_median(others,keys=keys)
    if fallback is not None: return {k:fallback[k].copy() for k in (keys if keys is not None else fallback)}
    keys=list(keys) if keys is not None else list(updates[index].keys())
    return {k:np.zeros_like(updates[index][k]) for k in keys}

def topk_delta(d,fraction):
    out={}; bits=0
    for k,v in d.items():
        flat=v.ravel(); keep=max(1,int(np.ceil(fraction*len(flat)))); ids=np.argpartition(np.abs(flat),-keep)[-keep:]
        z=np.zeros_like(flat); z[ids]=flat[ids]; out[k]=z.reshape(v.shape)
        bits+=keep*(32+max(1,int(np.ceil(np.log2(len(flat))))))
    return out,int(bits)

def topk_payload_bits(model,fraction):
    return sum(topk_delta({k:np.zeros_like(v) for k,v in model.items()},fraction)[1] for _ in [0])

def compress_error_feedback(d,residual,fraction):
    eff=add_deltas(d,residual) if residual is not None else d; tx,bits=topk_delta(eff,fraction)
    return tx,add_deltas(eff,neg_delta(tx)),bits

def local_train(global_,client,cfg,mu=0.0,control=None,server_control=None,seed=0,class_weights=None,trainable_keys=None):
    rng=np.random.default_rng(seed); m=clone(global_); X,y=client['train_x'],client['train_y']; steps=0
    trainable=list(m.keys()) if trainable_keys is None else list(trainable_keys)
    for _ in range(cfg['local_epochs']):
        order=rng.permutation(len(y))
        for s in range(0,len(order),cfg['batch_size']):
            ids=order[s:s+cfg['batch_size']]; xb,yb=X[ids],y[ids]
            logits,h,h0=forward(m,xb); p=softmax(logits); p[np.arange(len(yb)),yb]-=1.0
            if class_weights is not None:
                row_w=class_weights[yb]; p*=row_w[:,None]; denom=max(float(row_w.sum()),1.0)
            else: denom=float(max(len(yb),1))
            p/=denom; gW2=h.T@p; gb2=p.sum(0); gh=p@m['W2'].T; gh[h0<=0]=0; gW1=xb.T@gh; gb1=gh.sum(0)
            grads={'W1':gW1,'b1':gb1,'W2':gW2,'b2':gb2}
            for k in trainable:
                if mu: grads[k]+=mu*(m[k]-global_[k])
                if control is not None and server_control is not None: grads[k]+=server_control[k]-control[k]
                m[k]-=cfg['lr']*grads[k].astype(np.float32)
            steps+=1
    loss,acc=evaluate(m,client['val_x'],client['val_y'])
    new_control=None
    if control is not None and server_control is not None:
        denom=max(steps*cfg['lr'],1e-12)
        new_control={k:(control[k]-server_control[k]+(global_[k]-m[k])/denom).astype(np.float32) for k in control}
    return m,{'loss':loss,'acc':acc,'steps':steps,'new_control':new_control}


def network_trace(cfg,seed):
    # Direct cloud and HAFI access use identical per-client access traces.
    rng=np.random.default_rng(seed); out=[]
    for _ in range(cfg['rounds']):
        client_latency=rng.uniform(*cfg['latency_ms'],cfg['num_clients'])
        client_bandwidth=rng.uniform(*cfg['bandwidth_mbps'],cfg['num_clients'])
        out.append({'client_latency':client_latency,'client_bandwidth':client_bandwidth,
                    'cloud_latency':client_latency.copy(),'cloud_bandwidth':client_bandwidth.copy(),
                    'edge_latency':rng.uniform(*cfg['edge_latency_ms'],cfg['edge_clusters']),
                    'edge_bandwidth':rng.uniform(*cfg['edge_bandwidth_mbps'],cfg['edge_clusters'])})
    return out

def transmission_ok(bits,latency_ms,bandwidth_mbps,deadline_ms):
    total_ms=float(latency_ms+(bits/max(bandwidth_mbps*1e6,1.0))*1000)
    return total_ms<=deadline_ms,total_ms

def update_reputation(state,similarity,reliability):
    agreement=float(np.clip((similarity+1.0)/2.0,0.0,1.0))
    quality=0.90*agreement+0.10*np.clip(reliability,0.0,1.0)
    target=0.02+0.98*quality
    state['rep']=0.65*state['rep']+0.35*target
    return float(np.clip(state['rep'],0.02,1.0))

def trust_factor(edge_mean_rep,edge_reliability,power=4.0):
    return float(np.clip(np.clip(float(edge_mean_rep),0.02,1.0)**float(power)*np.clip(edge_reliability,0.0,1.0),1e-6,1.0))

def edge_cloud_weight(edge_mass,edge_mean_rep,edge_reliability,mode='mass',power=4.0):
    tf=trust_factor(edge_mean_rep,edge_reliability,power)
    if mode=='mass': return max(float(edge_mass),1e-6)
    if mode=='trust': return max(tf,1e-6)
    if mode=='mass_trust': return max(float(edge_mass)*tf,1e-6)
    raise ValueError(f'Unknown HAFI cloud weight mode: {mode}')

def end_to_end_ms(access_max_ms,backhaul_ms,processing_ms=0.0): return float(access_max_ms+processing_ms+backhaul_ms)

def edge_wait_budget_ms(deadline_ms,estimated_backhaul_ms,processing_ms,guard_ms=5.0):
    # Reserve enough time for the estimated backhaul + edge processing + guard; the remainder is the access arrival window.
    return max(0.0,float(deadline_ms)-float(estimated_backhaul_ms)-float(processing_ms)-float(guard_ms))


def run_fl(dataset_name,algorithm,Xtr,ytr,Xte,yte,seed,rounds=None,cfg_overrides=None):
    cfg=dict(CFG); cfg.update(cfg_overrides or {}); cfg['rounds']=rounds if rounds is not None else cfg['rounds']
    n_clients=cfg['num_clients']; classes=int(max(ytr.max(),yte.max())+1)
    clients=make_clients(Xtr,ytr,n_clients,cfg['alpha'],seed,cfg.get('client_noise_fraction',0.0),cfg.get('client_noise_rate',1.0))
    schedule=make_schedule(n_clients,cfg['rounds'],cfg['dropout_range'],seed+10); net=network_trace(cfg,seed+20)
    edges=client_edges(clients,cfg['edge_clusters'],seed+30)
    global_model=init_model(Xtr.shape[1],classes,cfg['hidden'],seed+40)
    personalized=[clone(global_model) for _ in range(n_clients)]
    server_control={k:np.zeros_like(v) for k,v in global_model.items()}
    client_controls=[{k:np.zeros_like(v) for k,v in global_model.items()} for _ in range(n_clients)]
    states=[{'rep':0.75,'reliability':1.0} for _ in range(n_clients)]
    client_residuals=[{k:np.zeros_like(v) for k,v in global_model.items()} for _ in range(n_clients)]
    edge_residuals={e:{k:np.zeros_like(v) for k,v in global_model.items()} for e in range(cfg['edge_clusters'])}
    class_weights=make_class_weights(ytr) if cfg.get('class_weighted_local_loss',False) else None
    lr_value=cfg.get('lr',0.20)
    if cfg.get('use_tuned_lr',True): lr_value=selected_lr_map.get(dataset_name,{}).get(algorithm,lr_value)
    rows=[]; full_bits=param_count(global_model)*32; topk_bits=topk_payload_bits(global_model,cfg['topk_fraction'])
    is_topk=algorithm in {'FedAvg TopK','HAFI-FL TopK'}; shared_keys=['W1','b1']; personal_keys=['W2','b2']
    previous_global_delta={k:np.zeros_like(v) for k,v in global_model.items()}

    for rnd in range(cfg['rounds']):
        item=schedule[rnd]; nt=net[rnd]; active=item['active']
        flat_updates=[]; flat_weights=[]; scaffold_deltas=[]; edge_records=defaultdict(list)
        client_attempt_bits=client_success_bits=0; backhaul_attempt_bits=backhaul_success_bits=0
        client_deadline_misses=edge_e2e_deadline_misses=0; successful_access_clients=successful_e2e_clients=successful_edges=0
        edge_partial_count=edge_no_arrival_count=edge_quorum_misses=edge_backhaul_miss_count=0; late_to_edge_clients=0
        access_times_by_client={}; edge_e2e_times=[]; edge_selected_fractions=[]; edge_rep_values=[]; corrupted_ids=[]; saved_client_residuals={}; delivered_hafi_clients=set()

        for cid in active:
            if algorithm=='Personalized-FL':
                base=clone(global_model)
                for k in personal_keys: base[k]=personalized[cid][k].copy()
            else:
                base=global_model
            use_scaffold=algorithm=='SCAFFOLD'; mu=cfg['fedprox_mu'] if algorithm=='FedProx' else 0.0
            local_cfg=dict(cfg); local_cfg['lr']=lr_value
            trainable=shared_keys if algorithm=='Personalized-FL' else None
            lm,report=local_train(base,clients[cid],local_cfg,mu=mu,
                                  control=client_controls[cid] if use_scaffold else None,
                                  server_control=server_control if use_scaffold else None,
                                  seed=seed+1000*rnd+cid,class_weights=class_weights,trainable_keys=trainable)
            if clients[cid].get('is_corrupted'): corrupted_ids.append(cid)

            if algorithm=='Personalized-FL':
                # FedPer: shared backbone is federated, classification head stays local.
                for k in personal_keys: personalized[cid][k]=lm[k].copy()
                d_for_send={k:(lm[k]-global_model[k] if k in shared_keys else np.zeros_like(global_model[k])) for k in global_model}
            else:
                d_for_send=delta(lm,base)

            if is_topk:
                transmitted,new_res,bits=compress_error_feedback(d_for_send,client_residuals[cid],cfg['topk_fraction'])
                pre_compress_res=add_deltas(d_for_send,client_residuals[cid])  # FIX 2: full signal before compression
            else:
                transmitted,bits=d_for_send,full_bits; new_res=client_residuals[cid]; pre_compress_res=None
            client_attempt_bits+=bits
            use_hafi=algorithm.startswith('HAFI-FL')
            direct_latency=nt['cloud_latency'][cid]; direct_bw=nt['cloud_bandwidth'][cid]
            access_latency=nt['client_latency'][cid]; access_bw=nt['client_bandwidth'][cid]
            # Deadline policy: common_e2e is the primary application-SLA comparison; two_stage is a labelled sensitivity.
            if use_hafi and cfg.get('deadline_policy','common_e2e')=='two_stage':
                access_deadline_ms=float(cfg.get('hafi_two_stage_deadline_ms',cfg['deadline_ms']))
            else:
                access_deadline_ms=float(cfg['deadline_ms'])
            ok,tx_ms=transmission_ok(bits,access_latency if use_hafi else direct_latency,access_bw if use_hafi else direct_bw,access_deadline_ms)
            access_times_by_client[cid]=tx_ms
            if not ok:
                client_deadline_misses+=1; states[cid]['reliability']*=0.90
                if is_topk: client_residuals[cid]=add_deltas(d_for_send,client_residuals[cid])
                continue
            successful_access_clients+=1; client_success_bits+=bits; client_residuals[cid]=new_res
            states[cid]['reliability']=min(1.0,0.95*states[cid]['reliability']+0.05)
            if pre_compress_res is not None: saved_client_residuals[cid]=pre_compress_res  # FIX 2
            if use_hafi: edge_records[edges[cid]].append((cid,transmitted,d_for_send,clients[cid]['size'],tx_ms))
            else: flat_updates.append(transmitted); flat_weights.append(clients[cid]['size'])
            if use_scaffold and report['new_control'] is not None:
                scaffold_deltas.append({k:report['new_control'][k]-client_controls[cid][k] for k in client_controls[cid]}); client_controls[cid]=report['new_control']

        accepted_updates=[]; accepted_weights=[]; accepted_edge_ids=[]; cloud_message_count=0
        if algorithm.startswith('HAFI-FL'):
            for eid in sorted(edge_records):
                group=edge_records[eid]; group_sorted=sorted(group,key=lambda x:x[4])
                estimated_edge_bits=topk_bits if algorithm=='HAFI-FL TopK' else full_bits
                estimated_backhaul_ms=nt['edge_latency'][eid]+(estimated_edge_bits/max(nt['edge_bandwidth'][eid]*1e6,1.0))*1000.0
                if cfg.get('deadline_policy','common_e2e')=='two_stage':
                    wait_budget=float(cfg.get('hafi_two_stage_deadline_ms',cfg['deadline_ms']))
                    edge_stage_deadline_ms=float(cfg.get('hafi_two_stage_deadline_ms',cfg['deadline_ms']))
                else:
                    wait_budget=edge_wait_budget_ms(cfg['deadline_ms'],estimated_backhaul_ms,cfg.get('edge_processing_ms',5.0),cfg.get('edge_wait_guard_ms',5.0))
                    edge_stage_deadline_ms=float(cfg['deadline_ms'])
                arrived=[r for r in group_sorted if r[4] <= wait_budget]
                if not arrived:
                    edge_no_arrival_count+=1; continue
                selected=arrived
                if len(selected)<len(group_sorted): edge_partial_count+=1; late_to_edge_clients += len(group_sorted)-len(selected)
                quorum=max(1,int(math.ceil(cfg['edge_quorum_fraction']*len(group_sorted)))); quorum_met=len(selected)>=quorum
                if not quorum_met:  # FIX 3: an edge with too few on-time clients does not aggregate
                    edge_quorum_misses+=1; continue
                edge_selected_fractions.append(len(selected)/max(len(group_sorted),1))

                raw_updates=[r[2] for r in selected]
                # Reputation reference is leave-one-out and coordinate-wise robust. It never uses the candidate itself.
                shared_refs=[]; selected_reps=[]; weighted=[]; weights=[]
                for j,(cid,td,raw_delta,sz,tx_ms) in enumerate(selected):
                    ref=leave_one_out_reference(raw_updates,j,fallback=previous_global_delta,keys=['W1','b1'])
                    sim=cosine_models(raw_delta,ref,keys=['W1','b1'])
                    rep=1.0 if not cfg.get('hafi_reputation',True) else update_reputation(states[cid],sim,states[cid]['reliability'])
                    weighted.append(td); weights.append(sz*(rep**cfg.get('reputation_power',4.0))); selected_reps.append(rep); edge_rep_values.append(rep)
                edge_delta=add_models(weighted,weights); edge_mass=float(sum(r[3] for r in selected))
                edge_mean_trust=float(np.mean(selected_reps)) if selected_reps else 1.0
                edge_reliability=float(np.mean([states[cid]['reliability'] for cid,_,_,_,_ in selected])) if selected else 1.0
                cw=edge_cloud_weight(edge_mass,edge_mean_trust,edge_reliability,cfg.get('hafi_cloud_weight_mode','mass'),cfg.get('reputation_power',4.0))
                if algorithm=='HAFI-FL TopK': saved_edge_res=edge_residuals[eid]; send_delta,edge_res,bits=compress_error_feedback(edge_delta,edge_residuals[eid],cfg['topk_fraction']); edge_residuals[eid]=edge_res
                else: send_delta,bits=edge_delta,full_bits
                backhaul_attempt_bits+=bits
                backhaul_ms=nt['edge_latency'][eid]+(bits/max(nt['edge_bandwidth'][eid]*1e6,1.0))*1000.0
                access_max=max(r[4] for r in selected); e2e_ms=end_to_end_ms(access_max,backhaul_ms,cfg.get('edge_processing_ms',5.0)); edge_e2e_times.append(e2e_ms)
                deadline_ok=(e2e_ms<=cfg['deadline_ms']) if cfg.get('deadline_policy','common_e2e')=='common_e2e' else (backhaul_ms+cfg.get('edge_processing_ms',5.0)<=edge_stage_deadline_ms)
                if not deadline_ok:
                    edge_e2e_deadline_misses+=1; edge_backhaul_miss_count+=1
                    if algorithm=='HAFI-FL TopK':
                        edge_residuals[eid]=add_deltas(edge_delta,saved_edge_res)  # FIX 1
                        delivered_hafi_clients.update(r[0] for r in selected)  # FIX 1b: the edge keeps these updates, so clients must not resend them
                    continue
                cloud_message_count+=1; successful_edges+=1; successful_e2e_clients+=len(selected); backhaul_success_bits+=bits  # FIX 4
                delivered_hafi_clients.update(r[0] for r in selected)
                accepted_updates.append(send_delta); accepted_weights.append(cw); accepted_edge_ids.append(eid)
            if accepted_updates:
                old_global=clone(global_model)
                global_model=apply_delta(global_model,add_models(accepted_updates,accepted_weights))
                previous_global_delta=delta(global_model,old_global)
        elif flat_updates:
            cloud_message_count=len(flat_updates); successful_e2e_clients=successful_access_clients
            global_model=apply_delta(global_model,add_models(flat_updates,flat_weights))

        # FIX 2: a HAFI TopK client whose update was dropped at/after the edge keeps its full un-sent signal.
        if algorithm=='HAFI-FL TopK':
            for cid_,res_ in saved_client_residuals.items():
                if cid_ not in delivered_hafi_clients: client_residuals[cid_]=res_

        # Correct FedPer behavior: sync the newly aggregated shared backbone to every client,
        # while keeping each client's local classifier head.
        personalized_shared_sync_max_abs=0.0
        if algorithm=='Personalized-FL':
            for cid in range(n_clients):
                for k in shared_keys:
                    old_shared=personalized[cid][k]  # FIX 5: measure the change before overwriting
                    personalized[cid][k]=global_model[k].copy()
                    personalized_shared_sync_max_abs=max(personalized_shared_sync_max_abs,float(np.max(np.abs(old_shared-global_model[k]))))

        if algorithm=='SCAFFOLD' and scaffold_deltas:
            cd=add_models(scaffold_deltas,[1.0]*len(scaffold_deltas)); factor=len(scaffold_deltas)/max(n_clients,1)
            for k in server_control: server_control[k]+=factor*cd[k]

        # FedPer common global-test metric = mean accuracy of the personalized client models on the same held-out global test set.
        global_loss,global_acc=evaluate(global_model,Xte,yte)
        if algorithm=='Personalized-FL':
            client_common_test=[evaluate(personalized[cid],Xte,yte)[1] for cid in range(n_clients)]
            global_acc=float(np.mean(client_common_test))
        local_acc=[evaluate(personalized[cid] if algorithm=='Personalized-FL' else global_model,clients[cid]['val_x'],clients[cid]['val_y'])[1] for cid in range(n_clients)]
        primary=float(global_acc); local_mean=float(np.mean(local_acc)); local_std=float(np.std(local_acc))
        e2e_all=([access_times_by_client[cid] for cid in active if cid in access_times_by_client] if not algorithm.startswith('HAFI-FL') else edge_e2e_times)
        total_deadline_misses=client_deadline_misses+edge_e2e_deadline_misses
        reps=np.asarray([s['rep'] for s in states],dtype=float); clean_rep=[states[cid]['rep'] for cid in range(n_clients) if not clients[cid].get('is_corrupted')]; bad_rep=[states[cid]['rep'] for cid in range(n_clients) if clients[cid].get('is_corrupted')]
        rows.append({
            'dataset':dataset_name,'algorithm':algorithm,'seed':seed,'round':rnd+1,
            'primary_accuracy':primary,'accuracy':primary,'evaluation_basis':'global_test',
            'global_test_accuracy':global_acc,'personalized_local_accuracy':local_mean if algorithm=='Personalized-FL' else np.nan,
            'loss':global_loss,'algorithm_lr':lr_value,'cloud_weight_mode':cfg.get('hafi_cloud_weight_mode','mass'),'reputation_power':cfg.get('reputation_power',4.0),
            'class_weighted_local_loss':bool(cfg.get('class_weighted_local_loss',False)),
            'client_uplink_bits':client_attempt_bits,'successful_client_uplink_bits':client_success_bits,'backhaul_bits':backhaul_attempt_bits,'successful_backhaul_bits':backhaul_success_bits,
            'total_communication_bits':client_attempt_bits+backhaul_attempt_bits,'successful_communication_bits':client_success_bits+backhaul_success_bits,
            'cloud_facing_bits':backhaul_attempt_bits if algorithm.startswith('HAFI-FL') else client_attempt_bits,'communication_mb':(client_attempt_bits+backhaul_attempt_bits)/8/1e6,
            'client_deadline_misses':client_deadline_misses,'edge_e2e_deadline_misses':edge_e2e_deadline_misses,'edge_deadline_misses':edge_e2e_deadline_misses,'deadline_misses':total_deadline_misses,
            'access_deadline_miss_rate':client_deadline_misses/max(len(active),1),'edge_e2e_miss_rate':edge_e2e_deadline_misses/max(len(edge_records),1) if algorithm.startswith('HAFI-FL') else 0.0,
            'deadline_miss_rate':1-successful_e2e_clients/max(len(active),1),'scheduled_active_clients':len(active),'successful_access_clients':successful_access_clients,'successful_e2e_clients':successful_e2e_clients,
            'client_level_miss_rate':1-successful_e2e_clients/max(len(active),1),'successful_edges':successful_edges,'edge_attempt_count':len(edge_records),'edge_partial_count':edge_partial_count,'edge_no_arrival_count':edge_no_arrival_count,
            'edge_backhaul_miss_count':edge_backhaul_miss_count,'edge_quorum_misses':edge_quorum_misses,'late_to_edge_clients':late_to_edge_clients,'mean_edge_selected_fraction':float(np.mean(edge_selected_fractions)) if edge_selected_fractions else np.nan,
            'participation_rate':successful_e2e_clients/max(len(active),1),'scheduled_dropout_rate':item['dropout_rate'],'effective_dropout_rate':1-successful_e2e_clients/max(len(active),1),
            'local_accuracy_mean':local_mean,'local_accuracy_std':local_std,
            'mean_reputation':float(np.mean(reps)) if algorithm.startswith('HAFI-FL') else np.nan,'mean_reputation_std':float(np.std(reps)) if algorithm.startswith('HAFI-FL') else np.nan,
            'mean_reputation_clean':float(np.mean(clean_rep)) if (algorithm.startswith('HAFI-FL') and clean_rep) else np.nan,'mean_reputation_corrupted':float(np.mean(bad_rep)) if (algorithm.startswith('HAFI-FL') and bad_rep) else np.nan,
            'reputation_gap_clean_minus_corrupted':(float(np.mean(clean_rep))-float(np.mean(bad_rep))) if (algorithm.startswith('HAFI-FL') and clean_rep and bad_rep) else np.nan,
            'mean_access_tx_ms':float(np.mean(list(access_times_by_client.values()))) if access_times_by_client else np.nan,'mean_e2e_ms':float(np.mean(e2e_all)) if e2e_all else np.nan,'max_e2e_ms':float(np.max(e2e_all)) if e2e_all else np.nan,
            'edge_payload_count':len(accepted_edge_ids),'cloud_message_count':cloud_message_count,'corrupted_client_count':len(corrupted_ids),'corrupted_client_ids':','.join(map(str,sorted(corrupted_ids))),
            'deadline_policy':cfg.get('deadline_policy','common_e2e'),'personalized_shared_sync_max_abs':personalized_shared_sync_max_abs
        })
    return pd.DataFrame(rows)


# Learning rates: Kaggle run-2 tuned values, exactly as in the RL communication notebooks.
selected_lr_map={'MNIST':{'HAFI-FL':0.2,'HAFI-FL TopK':0.2},'Fashion-MNIST':{'HAFI-FL':0.1,'HAFI-FL TopK':0.2}}

DATASET_SPECS={
 'MNIST':(['hojjatk/mnist-dataset'],[['train-images-idx3-ubyte','t10k-images-idx3-ubyte'],['train-images-idx3-ubyte.gz','t10k-images-idx3-ubyte.gz']],load_mnist),
 'Fashion-MNIST':(['zalando-research/fashionmnist'],[['fashion-mnist_train.csv','fashion-mnist_test.csv'],['train-images-idx3-ubyte','t10k-images-idx3-ubyte']],load_fashion),
}

def make_local_dataset(name, n_train, n_test, seed):
    """Deterministic synthetic stand-in (same as client_selection.ipynb local mode). Tests/smoke only."""
    dims={'MNIST':784,'Fashion-MNIST':784,'ECG':187,'AG-News':256}
    classes={'MNIST':10,'Fashion-MNIST':10,'ECG':5,'AG-News':4}
    rng=np.random.default_rng(seed)
    d,k=dims[name],classes[name]
    centers=rng.normal(0.0,1.0,(k,d)).astype(np.float32)
    def sample(n):
        y=np.arange(n,dtype=np.int64)%k; rng.shuffle(y)
        X=centers[y]+rng.normal(0.0,0.35,(n,d)).astype(np.float32)
        return X,y
    return (*sample(n_train),*sample(n_test))

def load_datasets(names=('MNIST','Fashion-MNIST'),allow_synthetic=False,synthetic_sizes=(15000,3000)):
    """Load the real Kaggle datasets. With allow_synthetic=True, missing ones become synthetic (labelled as such)."""
    out={}; source={}
    for offset,name in enumerate(names):
        slug,markers,loader=DATASET_SPECS[name]
        root=_find_dataset_root(slug[0],markers)
        if root is None:
            if not allow_synthetic: raise FileNotFoundError(f'Kaggle dataset for {name} not found under {DATA_ROOT_CANDIDATES}')
            out[name]=make_local_dataset(name,synthetic_sizes[0],synthetic_sizes[1],SEED+offset); source[name]='synthetic'
        else:
            out[name]=loader(root,CFG['train_limit'],CFG['test_limit']); source[name]=root
    return out,source
