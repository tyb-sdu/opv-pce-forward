"""Use one 40-epoch final learning trajectory to evaluate the selected checkpoint and a fixed epoch."""
from compare import *
def record(model,h,e,folder,workers,pending):
    folder.mkdir(exist_ok=True)
    values=cp.structure_vectors(model,smiles[np.r_[a,b]],device)
    assert values.shape==(len(a)+len(b),2*h)
    with torch.inference_mode():
        ref=model.fingerprint([cp.molecular_batch(smiles[a[:16],k],device) for k in range(2)]).cpu().numpy()
    err=float(np.abs(values[:16]-ref).max())
    emit(folder/'check.json',dict(peakGB=torch.cuda.max_memory_allocated(device)/1e9,params=sum(p.numel() for p in model.parameters()),max_error=err))
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'compound_vector_dimensions':h,'depth':cp.DEPTH,'network_context_dimensions':fit_x.shape[1],'target_mean':float(y[a].mean()),'target_scale':float(y[a].std())},folder/'model_chemprop.pt')
    np.testing.assert_allclose(values[:16],ref,rtol=2e-4,atol=2e-5)
    pending.append(workers.submit(test,values,e,h,folder))
    print('SAVED',h,e,folder.name,flush=True)
def extended(h,workers,pending):
    folder=HERE/str(h);folder.mkdir(exist_ok=True)
    fixed=HERE/f'fixed40_{h}'
    cp.HIDDEN_SIZE=h
    torch.cuda.reset_peak_memory_stats(device)
    print('WIDTH',h,time.strftime('%X'),flush=True)
    if not (folder/'selection.json').exists():
        jobs=[]
        def inner_check(model,e):
            learned=cp.structure_vectors(model,smiles[np.r_[inner,val]],device)
            jobs.append(workers.submit(validate,learned,e,folder))
        cp.train_encoder(smiles[inner],ix,y[inner],40,device,phase=f'{h}_inner',checkpoint=inner_check)
        checks=[job.result() for job in jobs]
        assert [s['epoch'] for s in checks]==list(cp.CHECKPOINTS)
        best=max(checks,key=lambda s:(s['pearson_r'],-s['mae_pce_pp'],-s['epoch']))
        emit(folder/'selection.json',dict(best=best,checks=checks))
    chosen=json.loads((folder/'selection.json').read_text())['best']['epoch']
    print('LOCK',h,chosen,flush=True)
    targets={chosen:folder}
    if chosen!=40:targets[40]=fixed
    targets={e:dest for e,dest in targets.items() if not (dest/'scores.json').exists()}
    if not targets:return
    gc.collect();torch.cuda.empty_cache()
    def final_check(model,e):
        if e in targets:record(model,h,e,targets[e],workers,pending)
    cp.train_encoder(smiles[a],fit_x,y[a],max(targets),device,phase=f'{h}_final',checkpoint=final_check)
    print('GPU_DONE',h,time.strftime('%X'),flush=True)
if __name__=='__main__':
    failures=[]
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending=[]
        for h in (list(map(int,sys.argv[1:])) or dims):
            try:extended(h,workers,pending)
            except Exception:
                traceback.print_exc()
                failures.append(h)
            gc.collect();torch.cuda.empty_cache()
        for t in pending:t.result()
    assert not failures,failures
    print('FINISHED',flush=True)
