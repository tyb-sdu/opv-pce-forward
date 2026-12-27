"""Reload our saved ExtraTrees estimators, reapply the frozen process transform and confirm all test predictions."""
from pathlib import Path
import sys,json,gc
import numpy as np,pandas as pd
from scipy.stats import pearsonr
import joblib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import prepare
import torch
import run_chemprop as cp
def main():
    df=pd.read_csv('comparison.csv')
    base=pd.read_pickle(ROOT/'process_and_flags.pkl')
    files=np.load(ROOT/'inputs_and_split.npz')
    a,b=files['a'],files['b']
    pred=pd.read_csv('predictions.csv')
    smiles=pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False).to_numpy()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev=torch.device('cuda:0')
    log=[]
    for row in df.drop_duplicates('folder').itertuples():
        path=HERE/row.folder
        forest=joblib.load(path/'model_extra.joblib')
        arrays=np.load(path/'embeddings.npz')
        test=arrays['test']
        keep=arrays['keep']
        np.testing.assert_array_equal(keep,forest['embedding_columns_used'])
        context=forest['context_transformer'].transform(base.iloc[b])
        np.testing.assert_allclose(context,files['process_test'])
        inp=np.column_stack([context,test[:,keep]])
        yp=forest['model'].predict(inp)
        error=float(np.max(np.abs(yp-pred[row.prediction].to_numpy())))
        assert error<1.e-9
        for other in df[df.folder==row.folder].prediction:
            np.testing.assert_allclose(yp,pred[other].to_numpy(),rtol=0,atol=1.e-9)
        saved=torch.load(path/'model_chemprop.pt',map_location='cpu',weights_only=True)
        cp.HIDDEN_SIZE=int(row.dim)
        model=cp.make_model(93)
        model.load_state_dict(saved['state_dict'],strict=True)
        model=model.to(dev).eval()
        assert saved['compound_vector_dimensions']==row.dim
        sample=np.random.default_rng(42).choice(len(b),32,replace=False)
        embeddings=cp.structure_vectors(model,smiles[b[sample]],dev)
        error2=np.abs(embeddings-test[sample])
        np.testing.assert_allclose(embeddings,test[sample],atol=3e-5,rtol=3e-4)
        log.append(dict(folder=row.folder,n=len(b),prediction_max_error=error,test_vector_sample=len(sample),vector_max_error=float(error2.max())))
        print(row.folder,len(b),error,error2.max(),flush=True)
        del model,saved,forest,arrays
        gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(log).to_csv('model_recheck.csv',index=False)
    print('RECHECKED',len(df),len(log))
if __name__=='__main__':main()
