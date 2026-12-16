# ============================================================
# Final Project - Robust Handwritten Digit Recognition Using HOG, Support Vector Machines and Convolutional Neural Networks
# Name: Azman Nazim, Paul Kabbya
# Date: 2026-12-16
# ============================================================
from pathlib import Path
import json, copy, csv
import numpy as np
import scipy, scipy.ndimage as ndi
import sklearn, skimage, torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from skimage.feature import hog
from skimage.transform import resize
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'outputs'; OUT.mkdir(exist_ok=True)
SEED=42; torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
D=load_digits(); X=D.images.astype(np.float32)/16.; y=D.target
train, rem=train_test_split(np.arange(len(y)),test_size=.40,stratify=y,random_state=SEED)
val,test=train_test_split(rem,test_size=.50,stratify=y[rem],random_state=SEED)
np.savez(OUT/'splits.npz',train=train,val=val,test=test)
def raw(a): return a.reshape(len(a),-1)
def hog_features(a):
    return np.array([hog(resize(im,(16,16),order=1,anti_aliasing=False,preserve_range=True),orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),block_norm='L2-Hys') for im in a])
def rotate(im,angle): return ndi.rotate(im,angle,reshape=False,order=1,mode='constant',cval=0,prefilter=False)
def transform(a,kind,level):
    if kind=='Noise': return np.clip(a+np.random.default_rng(123).normal(0,level,a.shape),0,1).astype(np.float32)
    if kind=='Rotation': return np.stack([rotate(im,level) for im in a]).astype(np.float32)
    return a.copy()
class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.layers=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.layers(x)
def tensor(a): return torch.from_numpy(a.astype(np.float32))[:,None,:,:]
def predict_cnn(net,a):
    net.eval()
    with torch.no_grad(): return net(tensor(a)).argmax(1).numpy()
def fit_cnn(aug=False):
    torch.manual_seed(SEED); rng=np.random.default_rng(SEED); order_rng=np.random.default_rng(SEED+1)
    net=CNN(); opt=torch.optim.Adam(net.parameters(),lr=.001); criterion=nn.CrossEntropyLoss()
    history=[]; best=-1
    for epoch in range(1,41):
        net.train(); losses=[]
        for ids in np.array_split(order_rng.permutation(len(train)),int(np.ceil(len(train)/64))):
            a=X[train[ids]].copy(); labels=y[train[ids]]
            if aug:
                for i in range(len(a)):
                    if rng.random()<.75:
                        a[i]=rotate(a[i],rng.uniform(-20,20)); a[i]=np.clip(a[i]+rng.normal(0,rng.uniform(0,.25),a[i].shape),0,1)
            opt.zero_grad(); loss=criterion(net(tensor(a)),torch.from_numpy(labels)); loss.backward(); opt.step(); losses.append(loss.item())
        acc=accuracy_score(y[val],predict_cnn(net,X[val])); history.append([epoch,float(np.mean(losses)),float(acc)])
        if acc>best: best=acc; best_epoch=epoch; best_state=copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state); return net,history,best_epoch,best
def main():
    models={}; details={}; histories={}; preds={}; results=[]
    for name,feat in [('Pixel SVM',raw),('HOG SVM',hog_features)]:
        tr,va=feat(X[train]),feat(X[val]); best=-1; grid=[]
        for C in [.1,1,10,100]:
            for gamma in ['scale',.01,.1,1]:
                m=SVC(C=C,gamma=gamma); m.fit(tr,y[train]); score=accuracy_score(y[val],m.predict(va)); grid.append([C,gamma,float(score)])
                if score>best: best=score; bm=m; bc=C; bg=gamma
        models[name]=lambda a,m=bm,f=feat:m.predict(f(a)); details[name]={'C':bc,'gamma':bg,'validation':best,'feature_dim':int(tr.shape[1]),'grid':grid}
    for name,aug in [('CNN',False),('Augmented CNN',True)]:
        net,h,epoch,best=fit_cnn(aug); models[name]=lambda a,m=net:predict_cnn(m,a); histories[name]=h; details[name]={'best_epoch':epoch,'validation':best,'parameters':sum(p.numel() for p in net.parameters())}; torch.save(net.state_dict(),OUT/(name.replace(' ','_')+'.pt'))
    scenarios=[('Clean','Clean',0)]+[(f'Noise {s:.2f}','Noise',s) for s in [.10,.20,.30]]+[(f'Rotation {r} deg','Rotation',r) for r in [10,20,30]]
    for label,kind,level in scenarios:
        a=transform(X[test],kind,level)
        for name,predict in models.items():
            p=predict(a); preds[(label,name)]=p
            results.append({'condition':label,'model':name,'accuracy':float(accuracy_score(y[test],p)),'macro_f1':float(f1_score(y[test],p,average='macro')),'correct':int((p==y[test]).sum())})
    with open(OUT/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    meta={'sizes':[len(train),len(val),len(test)],'class_counts':{k:np.bincount(y[v],minlength=10).tolist() for k,v in [('train',train),('val',val),('test',test)]},'models':details,'histories':histories,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'skimage':skimage.__version__,'torch':torch.__version__,'matplotlib':matplotlib.__version__},'results':results}
    (OUT/'results.json').write_text(json.dumps(meta,indent=2)); np.savez(OUT/'predictions.npz',y=y[test],**{f'{l}__{n}':p for (l,n),p in preds.items()})
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'savefig.dpi':250}); colors=['#455a64','#0072b2','#d55e00','#009e73']; markers=['o','s','^','D']
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),sharey=True)
    for ax,kind,levels,xlab in [(axes[0],'Noise',[0,.1,.2,.3],'Noise standard deviation'),(axes[1],'Rotation',[0,10,20,30],'Rotation (degrees)')]:
        labs=['Clean']+[f'Noise {v:.2f}' if kind=='Noise' else f'Rotation {v} deg' for v in levels[1:]]
        for name,c,m in zip(models,colors,markers):
            vals=[next(r['accuracy'] for r in results if r['condition']==l and r['model']==name)*100 for l in labs]; ax.plot(levels,vals,marker=m,color=c,label=name,lw=1.5,ms=4)
        ax.set_xlabel(xlab);ax.set_xticks(levels);ax.grid(alpha=.25);ax.set_ylim(0,102)
    axes[0].set_ylabel('Accuracy (%)');fig.legend(loc='upper center',ncol=4,frameon=False,fontsize=9);fig.tight_layout(rect=(0,0,1,.85));fig.savefig(OUT/'robustness.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7))
    for i,ax in enumerate(axes):
        for n,c in [('CNN',colors[2]),('Augmented CNN',colors[3])]:
            h=np.array(histories[n]); ax.plot(h[:,0],h[:,1] if i==0 else h[:,2]*100,label=n,color=c,lw=1.5)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss' if i==0 else 'Validation accuracy (%)');ax.grid(alpha=.25)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(OUT/'learning.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
    for ax,name in zip(axes,['CNN','Augmented CNN']):
        cm=confusion_matrix(y[test],preds[('Rotation 30 deg',name)],labels=np.arange(10));ax.imshow(cm,cmap='Blues',vmin=0,vmax=37);ax.set_title(name);ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_xticks(range(10));ax.set_yticks(range(10));
        for i in range(10):
            for j in range(10):
                if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>18 else '#102a43')
    fig.tight_layout();fig.savefig(OUT/'confusion.pdf',bbox_inches='tight');plt.close(fig)
    idx=[np.flatnonzero(y[test]==k)[0] for k in range(10)]
    fig,axes=plt.subplots(3,10,figsize=(7.1,2.7))
    for row,(label,kind,level) in enumerate([('Clean','Clean',0),('Noise .30','Noise',.3),('Rotation 30','Rotation',30)]):
        a=transform(X[test],kind,level); key=['Clean','Noise 0.30','Rotation 30 deg'][row]
        for col,k in enumerate(idx):
            ax=axes[row,col];ax.imshow(a[k],cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'{preds[(key,"CNN")][k]}/{preds[(key,"Augmented CNN")][k]}',fontsize=8,pad=2)
            if col==0:ax.set_ylabel(label,fontsize=8)
    fig.tight_layout(pad=.4);fig.savefig(OUT/'examples.pdf',bbox_inches='tight');plt.close(fig)
    print(json.dumps({k:{a:b for a,b in v.items() if a!='grid'} for k,v in details.items()},indent=2));print('\n'.join(str(r) for r in results));print(meta['sizes'])
if __name__=='__main__':main()
