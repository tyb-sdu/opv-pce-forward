import numpy as np
import pandas as pd
from compare_more import core,e,features,predict,CONFIGURATIONS,metric,Y,ROOT,HOLD

core.prepare_data()
a,b=np.arange(e.N),np.arange(e.N,len(Y))
fit,test=features(a,b)
pred=predict(CONFIGURATIONS["ExtraTrees_CDK"],fit,test)
prior=pd.read_csv(HOLD/"cdk"/"test_predictions.csv",encoding="utf-8-sig")
assert prior.sample_id.equals(e.TEST.sample_id)
np.testing.assert_allclose(prior["CDK-path8:ExtraTrees"],pred,rtol=0,atol=1e-7)
reported=metric(Y[b],pred)
pd.DataFrame([reported]).to_csv(ROOT/"extra_trees_original_DOI_reproduced.csv",index=False)
print("MATCHED PREVIOUS EXTRA TREES",reported,flush=True)
