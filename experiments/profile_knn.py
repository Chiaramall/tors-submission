"""Cosine KNN with fixed training reference and explicit test-time query profiles."""
import numpy as np
from scipy import sparse


def normalize_rows(x):
    x=sparse.csr_matrix(x,dtype=np.float32)
    norms=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.diags(np.divide(1,norms,out=np.zeros_like(norms),where=norms>0)) @ x


def sparse_topk(matrix,k):
    """Positive top-k, stable tie break by index; never store zero neighbors."""
    matrix=sparse.csr_matrix(matrix);rows=[];cols=[];values=[]
    for row in range(matrix.shape[0]):
        start,end=matrix.indptr[row:row+2]
        ids=matrix.indices[start:end];v=matrix.data[start:end]
        keep=v>0;ids=ids[keep];v=v[keep]
        if len(v)>k:
            threshold=np.partition(v,len(v)-k)[len(v)-k]
            keep=v>=threshold;ids=ids[keep];v=v[keep]
        order=np.lexsort((ids,-v))[:k]
        rows.extend([row]*len(order));cols.extend(ids[order]);values.extend(v[order])
    return sparse.csr_matrix((values,(rows,cols)),shape=matrix.shape,dtype=np.float32)


def query_matrix(sequences,n_items):
    rows=[];cols=[]
    for row,seq in enumerate(sequences):
        ids=sorted(set(seq));rows.extend([row]*len(ids));cols.extend(ids)
    return sparse.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(len(sequences),n_items))


class ProfileKNN:
    def __init__(self,train,k=100):
        if k<1:raise ValueError('k must be positive')
        self.train=sparse.csr_matrix(train,dtype=np.float32).copy()
        self.train.eliminate_zeros();self.train.data[:]=1
        self.k=k
        self.user_vectors=normalize_rows(self.train).tocsr()
        self.item_vectors=normalize_rows(self.train.T).tocsr()
        self.item_similarity=None

    def fit_item(self,block_size=128):
        blocks=[];n=self.item_vectors.shape[0]
        for start in range(0,n,block_size):
            stop=min(n,start+block_size)
            sim=(self.item_vectors[start:stop]@self.item_vectors.T).tocsr()
            sim=sim.tolil();sim[np.arange(stop-start),np.arange(start,stop)]=0
            blocks.append(sparse_topk(sim.tocsr(),self.k))
            if start%(block_size*20)==0:print(f'ItemKNN fit {stop}/{n}',flush=True)
        self.item_similarity=sparse.vstack(blocks,format='csr')

    def score(self,model,users,sequences):
        q=query_matrix(sequences,self.train.shape[1])
        if model=='ItemKNN':
            if self.item_similarity is None:raise ValueError('Call fit_item first')
            return (q@self.item_similarity).toarray()
        if model!='UserKNN':raise ValueError(model)
        sims=(normalize_rows(q)@self.user_vectors.T).tolil()
        # Exclude query user's own unperturbed reference profile.
        sims[np.arange(len(users)),np.asarray(users)]=0
        neighbors=sparse_topk(sims.tocsr(),self.k)
        return (neighbors@self.train).toarray()

    def centroid_ranking(self,full_history,visible_sequence):
        ids=sorted(set(full_history));vectors=self.item_vectors[ids]
        centroid=sparse.csr_matrix(vectors.mean(axis=0))
        visible=self.item_vectors[visible_sequence]
        norms=np.asarray(visible.multiply(visible).sum(axis=1)).ravel()
        c_norm=float(centroid.multiply(centroid).sum())
        cross=(visible@centroid.T).toarray().ravel()
        distances=np.sqrt(np.maximum(0,norms+c_norm-2*cross))
        order=sorted(range(len(visible_sequence)),key=lambda p:(distances[p],visible_sequence[p],p))
        return order,distances
