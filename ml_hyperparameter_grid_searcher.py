"""Grid-search k-NN hyperparameters (k, distance weighting) with a validation split."""
import math,random,itertools
from collections import Counter
def predict(X,y,x,k,weighted):
    pairs=sorted((math.dist(x,tx),ty) for tx,ty in zip(X,y))[:k]; votes=Counter()
    for d,label in pairs: votes[label]+=1/(d+1e-6) if weighted else 1
    return votes.most_common(1)[0][0]
def evaluate(Xtr,ytr,Xva,yva,k,weighted):
    return sum(predict(Xtr,ytr,x,k,weighted)==t for x,t in zip(Xva,yva))/len(yva)
def grid_search(X,y):
    idx=list(range(len(X))); random.Random(4).shuffle(idx); cut=int(.75*len(X)); tr,va=idx[:cut],idx[cut:]
    results=[]
    for k,weighted in itertools.product([1,3,5,7,11,15],[False,True]):
        acc=evaluate([X[i] for i in tr],[y[i] for i in tr],[X[i] for i in va],[y[i] for i in va],k,weighted)
        results.append((acc,k,weighted))
    return sorted(results,reverse=True)
def main():
    rng=random.Random(2); X=[];y=[]
    for i in range(200):
        c=i%2; X.append([rng.gauss(3*c,1),rng.gauss(2*c,1),rng.gauss(0,1)]); y.append(c)
    results=grid_search(X,y)
    for acc,k,w in results: print(f"k={k:2d} weighted={w!s:5} val_accuracy={acc:.3f}")
    print("Best:",results[0])
if __name__=="__main__": main()
