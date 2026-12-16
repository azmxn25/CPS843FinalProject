# ============================================================
# Final Project - Robust Handwritten Digit Recognition Using HOG, Support Vector Machines and Convolutional Neural Networks
# Name: Azman Nazim, Paul Kabbya
# Date: 2026-12-16
# ============================================================

# Imports and libraries
# Use Path for output locations, JSON/CSV for results, and copy for saving model weights.
from pathlib import Path
import json, copy, csv
# NumPy handles arrays; SciPy provides image rotation.
import numpy as np
import scipy, scipy.ndimage as ndi
# Load the machine learning, image processing and neural network libraries.
import sklearn, skimage, torch
# Load the built-in handwritten digit dataset; no separate download is required.
from sklearn.datasets import load_digits
# Create stratified dataset splits and import the SVM classifier.
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
# Accuracy, macro-F1 and confusion matrices are used to evaluate the models.
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
# HOG extracts edge orientation features; resize prepares images for HOG.
from skimage.feature import hog
from skimage.transform import resize
# Import PyTorch neural network layers and loss functions.
from torch import nn
import matplotlib
# Use a non-interactive plotting backend so figures can be saved without opening windows.
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Experiment setup and dataset preparation
# Automatically create the outputs folder beside this Python script.
OUT=Path(__file__).resolve().parent/'outputs'; OUT.mkdir(exist_ok=True)
# Set a fixed seed and configure PyTorch for deterministic CPU operations.
SEED=42; torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
# Load 1,797 grayscale digit images (8 x 8), normalize intensities from 0-16
# to 0-1, and store the digit labels separately.
D=load_digits(); X=D.images.astype(np.float32)/16.; y=D.target
# Reserve 40% of the dataset for validation and testing; stratify by digit.
train, rem=train_test_split(np.arange(len(y)),test_size=.40,stratify=y,random_state=SEED)
# Divide the remaining images equally into validation and test sets.
# The final split contains 1,078 training, 359 validation and 360 test images.
val,test=train_test_split(rem,test_size=.50,stratify=y[rem],random_state=SEED)
# Save the image indices so the exact data split can be reproduced.
np.savez(OUT/'splits.npz',train=train,val=val,test=test)

# Feature extraction and image transformations
# Flatten each 8 x 8 image into a vector of 64 raw pixel intensities.
def raw(a): return a.reshape(len(a),-1)
def hog_features(a):
    # Resize each image to 16 x 16 using bilinear interpolation, then extract HOG.
    # Use 9 orientation bins, 4 x 4 pixel cells, 2 x 2 cell blocks and L2-Hys normalization.
    # There are 3 x 3 overlapping blocks, each with 36 values (324 features total).
    return np.array([hog(resize(im,(16,16),order=1,anti_aliasing=False,preserve_range=True),orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),block_norm='L2-Hys') for im in a])
# Rotate an image about its center using bilinear interpolation.
# Keep the original image dimensions and fill outside pixels with zero.
def rotate(im,angle): return ndi.rotate(im,angle,reshape=False,order=1,mode='constant',cval=0,prefilter=False)
# Apply a controlled corruption to a batch of test images.
def transform(a,kind,level):
    # Add zero-mean Gaussian noise with the specified standard deviation.
    # The fixed seed gives all models the same noise pattern; clip intensities to [0, 1].
    if kind=='Noise': return np.clip(a+np.random.default_rng(123).normal(0,level,a.shape),0,1).astype(np.float32)
    # Apply the specified rotation angle in degrees to each image.
    if kind=='Rotation': return np.stack([rotate(im,level) for im in a]).astype(np.float32)
    # Return an unchanged copy for the clean test condition.
    return a.copy()

# Convolutional neural network (CNN)
# Both CNN variants use the same architecture; only their training inputs differ.
class CNN(nn.Module):
    def __init__(self):
        # The first convolution produces 16 feature maps of size 8 x 8; pooling reduces them to 4 x 4.
        # The second produces 32 feature maps of size 4 x 4; pooling reduces them to 2 x 2.
        # Flatten the 128 features, pass them through 64 hidden units, and output 10 class logits.
        # ReLU introduces nonlinearity; the network has 13,706 trainable parameters.
        super().__init__(); self.layers=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    # Forward pass: compute the ten class scores for an input batch.
    def forward(self,x): return self.layers(x)
# Convert images to float32 tensors and add a channel dimension: (N, 1, 8, 8).
def tensor(a): return torch.from_numpy(a.astype(np.float32))[:,None,:,:]
# Predict class labels without updating the trained model.
def predict_cnn(net,a):
    net.eval()
    # Disable gradient tracking and select the digit with the highest logit.
    with torch.no_grad(): return net(tensor(a)).argmax(1).numpy()

# CNN training
# Train either the standard CNN (aug=False) or the augmented CNN (aug=True).
def fit_cnn(aug=False):
    # Reset the initialization and augmentation seeds; use a separate seed for batch ordering.
    # This keeps the initial weights and shuffled batch order comparable across both CNNs.
    torch.manual_seed(SEED); rng=np.random.default_rng(SEED); order_rng=np.random.default_rng(SEED+1)
    # Initialize the model, Adam optimizer (learning rate 0.001), and cross-entropy loss.
    net=CNN(); opt=torch.optim.Adam(net.parameters(),lr=.001); criterion=nn.CrossEntropyLoss()
    # Keep the training history and track the best validation accuracy.
    history=[]; best=-1
    # Train for 40 epochs.
    for epoch in range(1,41):
        # Switch to training mode and reset the list of batch losses.
        net.train(); losses=[]
        # Shuffle the training indices and divide them into 17 batches of about 63-64 images.
        for ids in np.array_split(order_rng.permutation(len(train)),int(np.ceil(len(train)/64))):
            # Copy the selected images so augmentation does not modify the original dataset.
            a=X[train[ids]].copy(); labels=y[train[ids]]
            # Only the augmented CNN receives randomly transformed training images.
            if aug:
                for i in range(len(a)):
                    # Each image has a 75% chance of receiving both rotation and noise.
                    if rng.random()<.75:
                        # Rotate randomly between -20 and +20 degrees, then add Gaussian noise.
                        # Sample the noise standard deviation from 0 to 0.25 and clip intensities to [0, 1].
                        a[i]=rotate(a[i],rng.uniform(-20,20)); a[i]=np.clip(a[i]+rng.normal(0,rng.uniform(0,.25),a[i].shape),0,1)
            # Clear old gradients, calculate the loss, backpropagate, update weights and record the loss.
            opt.zero_grad(); loss=criterion(net(tensor(a)),torch.from_numpy(labels)); loss.backward(); opt.step(); losses.append(loss.item())
        # Evaluate on clean validation images and store the epoch, average batch loss and accuracy.
        acc=accuracy_score(y[val],predict_cnn(net,X[val])); history.append([epoch,float(np.mean(losses)),float(acc)])
        # Save a copy of the weights whenever validation accuracy strictly improves.
        # If epochs tie, retain the earlier checkpoint.
        if acc>best: best=acc; best_epoch=epoch; best_state=copy.deepcopy(net.state_dict())
    # Restore the best validation checkpoint rather than automatically using the final epoch.
    net.load_state_dict(best_state); return net,history,best_epoch,best

# Main experiment
def main():
    # Store trained predictors, model settings, learning histories, predictions and evaluation metrics.
    models={}; details={}; histories={}; preds={}; results=[]
    # Train the two classical baselines: raw-pixel SVM and HOG-feature SVM.
    for name,feat in [('Pixel SVM',raw),('HOG SVM',hog_features)]:
        # Extract training and validation features once before searching hyperparameters.
        tr,va=feat(X[train]),feat(X[val]); best=-1; grid=[]
        # Try four values of C (the penalty for classification errors).
        for C in [.1,1,10,100]:
            # Try four RBF kernel gamma settings, giving 16 combinations per SVM.
            for gamma in ['scale',.01,.1,1]:
                # Fit each candidate on training data and score it on validation data only.
                m=SVC(C=C,gamma=gamma); m.fit(tr,y[train]); score=accuracy_score(y[val],m.predict(va)); grid.append([C,gamma,float(score)])
                # Keep the first model that achieves the highest validation accuracy.
                if score>best: best=score; bm=m; bc=C; bg=gamma
        # Store a prediction function with its matching model and feature extractor.
        # Record the chosen parameters, feature dimension and full validation grid.
        models[name]=lambda a,m=bm,f=feat:m.predict(f(a)); details[name]={'C':bc,'gamma':bg,'validation':best,'feature_dim':int(tr.shape[1]),'grid':grid}
    # Train the standard and augmented CNNs using the same training procedure.
    for name,aug in [('CNN',False),('Augmented CNN',True)]:
        # Store each predictor, learning history, best epoch and parameter count.
        # Save the selected network weights as a .pt file.
        net,h,epoch,best=fit_cnn(aug); models[name]=lambda a,m=net:predict_cnn(m,a); histories[name]=h; details[name]={'best_epoch':epoch,'validation':best,'parameters':sum(p.numel() for p in net.parameters())}; torch.save(net.state_dict(),OUT/(name.replace(' ','_')+'.pt'))

    # Test evaluation
    # Evaluate clean images, three Gaussian noise levels and three positive rotation angles.
    scenarios=[('Clean','Clean',0)]+[(f'Noise {s:.2f}','Noise',s) for s in [.10,.20,.30]]+[(f'Rotation {r} deg','Rotation',r) for r in [10,20,30]]
    for label,kind,level in scenarios:
        # Generate one transformed test batch per condition, shared by all four models.
        a=transform(X[test],kind,level)
        for name,predict in models.items():
            # Predict test labels and retain them for the confusion matrices and sample plots.
            p=predict(a); preds[(label,name)]=p
            # Record overall accuracy, macro-F1 (equal weight per class) and correct prediction count.
            results.append({'condition':label,'model':name,'accuracy':float(accuracy_score(y[test],p)),'macro_f1':float(f1_score(y[test],p,average='macro')),'correct':int((p==y[test]).sum())})

    # Save experimental outputs
    # Write all 28 model-condition results to a CSV file.
    with open(OUT/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    # Collect split sizes, per-class counts, hyperparameters, histories, library versions and results.
    meta={'sizes':[len(train),len(val),len(test)],'class_counts':{k:np.bincount(y[v],minlength=10).tolist() for k,v in [('train',train),('val',val),('test',test)]},'models':details,'histories':histories,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'skimage':skimage.__version__,'torch':torch.__version__,'matplotlib':matplotlib.__version__},'results':results}
    # Save detailed metadata as JSON and test labels/predictions as a NumPy archive.
    (OUT/'results.json').write_text(json.dumps(meta,indent=2)); np.savez(OUT/'predictions.npz',y=y[test],**{f'{l}__{n}':p for (l,n),p in preds.items()})

    # Figure 1 output: robustness curves (Figure 3 in the report)
    # Set consistent plot fonts, colors and markers for the four classifiers.
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'savefig.dpi':250}); colors=['#455a64','#0072b2','#d55e00','#009e73']; markers=['o','s','^','D']
    # Create side-by-side plots with a shared accuracy axis.
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),sharey=True)
    # Plot noise severity on the left and rotation angle on the right.
    for ax,kind,levels,xlab in [(axes[0],'Noise',[0,.1,.2,.3],'Noise standard deviation'),(axes[1],'Rotation',[0,10,20,30],'Rotation (degrees)')]:
        # Include clean accuracy as the zero-severity reference in both plots.
        labs=['Clean']+[f'Noise {v:.2f}' if kind=='Noise' else f'Rotation {v} deg' for v in levels[1:]]
        for name,c,m in zip(models,colors,markers):
            # Retrieve the corresponding accuracy values, convert to percentages and plot each model.
            vals=[next(r['accuracy'] for r in results if r['condition']==l and r['model']==name)*100 for l in labs]; ax.plot(levels,vals,marker=m,color=c,label=name,lw=1.5,ms=4)
        # Label the axes, show the tested severity levels and use a consistent vertical scale.
        ax.set_xlabel(xlab);ax.set_xticks(levels);ax.grid(alpha=.25);ax.set_ylim(0,102)
    # Add the shared legend, save the robustness PDF and close the figure.
    axes[0].set_ylabel('Accuracy (%)');fig.legend(loc='upper center',ncol=4,frameon=False,fontsize=9);fig.tight_layout(rect=(0,0,1,.85));fig.savefig(OUT/'robustness.pdf',bbox_inches='tight');plt.close(fig)

    # Figure 2 output: CNN learning curves (Figure 2 in the report)
    # Create plots for training loss and clean validation accuracy over 40 epochs.
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7))
    for i,ax in enumerate(axes):
        for n,c in [('CNN',colors[2]),('Augmented CNN',colors[3])]:
            # Column 0 stores epochs, column 1 stores loss and column 2 stores validation accuracy.
            h=np.array(histories[n]); ax.plot(h[:,0],h[:,1] if i==0 else h[:,2]*100,label=n,color=c,lw=1.5)
        # Label each learning curve and add grid lines for readability.
        ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss' if i==0 else 'Validation accuracy (%)');ax.grid(alpha=.25)
    # Save the learning curves as a PDF.
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(OUT/'learning.pdf',bbox_inches='tight');plt.close(fig)

    # Figure 3 output: confusion matrices (Figure 4 in the report)
    # Compare both CNNs at the strongest tested rotation (30 degrees).
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
    for ax,name in zip(axes,['CNN','Augmented CNN']):
        # Rows represent true digits and columns represent predicted digits.
        # Use the same color scale for both models to make the counts comparable.
        cm=confusion_matrix(y[test],preds[('Rotation 30 deg',name)],labels=np.arange(10));ax.imshow(cm,cmap='Blues',vmin=0,vmax=37);ax.set_title(name);ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_xticks(range(10));ax.set_yticks(range(10));
        for i in range(10):
            for j in range(10):
                # Display nonzero counts in each cell; use white text on darker cells.
                if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>18 else '#102a43')
    # Save the two confusion matrices as a PDF.
    fig.tight_layout();fig.savefig(OUT/'confusion.pdf',bbox_inches='tight');plt.close(fig)

    # Figure 4 output: example digits (Figure 5 in the report)
    # Select the first held-out image of each true digit class, regardless of correctness.
    idx=[np.flatnonzero(y[test]==k)[0] for k in range(10)]
    # Arrange ten digit classes in columns and three test conditions in rows.
    fig,axes=plt.subplots(3,10,figsize=(7.1,2.7))
    for row,(label,kind,level) in enumerate([('Clean','Clean',0),('Noise .30','Noise',.3),('Rotation 30','Rotation',30)]):
        # Generate the corresponding test images and select the matching saved predictions.
        a=transform(X[test],kind,level); key=['Clean','Noise 0.30','Rotation 30 deg'][row]
        for col,k in enumerate(idx):
            # Display the grayscale image and label it with standard CNN/augmented CNN predictions.
            ax=axes[row,col];ax.imshow(a[k],cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'{preds[(key,"CNN")][k]}/{preds[(key,"Augmented CNN")][k]}',fontsize=8,pad=2)
            # Label the condition on the first image in each row.
            if col==0:ax.set_ylabel(label,fontsize=8)
    # Save the representative digit examples as a PDF.
    fig.tight_layout(pad=.4);fig.savefig(OUT/'examples.pdf',bbox_inches='tight');plt.close(fig)

    # Print the selected model settings, test metrics and dataset split sizes to the terminal.
    print(json.dumps({k:{a:b for a,b in v.items() if a!='grid'} for k,v in details.items()},indent=2));print('\n'.join(str(r) for r in results));print(meta['sizes'])

# Run the experiment when this file is executed directly.
if __name__=='__main__':main()
