from experiment import mast,p0,np,nx
import csv

def save(name,rows):
    with open('tables/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    c,e=mast()
    rows=[]
    same=c[:,None]==c
    for g in range(10):
        n=int((c==g).sum())
        a=int((e[c==g]&same[c==g]).sum())
        b=int(e[c==g].sum())-a
        rows.append(dict(instance=g,users=n,inside=a,outside=b,inside_possible=n*(n-1),outside_possible=n*(len(c)-n),density_in=a/n/(n-1),density_out=b/n/(len(c)-n)))
    save('instances',rows)
    rows=[]
    for j,r in enumerate(csv.DictReader(open(p0.repo/'mycode/lfr_counts.csv'))):
        params={k:(float(v) if k in ['mu','tau1','tau2'] else int(v)) for k,v in r.items() if k not in ['community_count','edges','networkx_version']}
        assert nx.__version__==r['networkx_version']
        np.random.seed(2023)
        graph=nx.LFR_benchmark_graph(**params)
        parts=set(frozenset(graph.nodes[k]['community']) for k in graph)
        sizes=sorted(map(len,parts))
        assert nx.community.is_partition(graph,parts) and len(graph)==params['n'] and len(parts)==int(r['community_count']) and graph.size()==int(r['edges'])
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        labels=np.array([min(graph.nodes[k]['community']) for k in range(len(graph))])
        a=nx.to_numpy_array(graph,nodelist=list(range(len(graph))),dtype=bool)
        np.savez_compressed(f'runs/lfr_{len(graph)}.npz',A=a,C=labels)
        rows.append(dict(**r,edges_clean=graph.size(),degree=2*graph.size()/len(graph),min_size=min(sizes),median=np.median(sizes),max_size=max(sizes),sizes=' '.join(map(str,sizes))))
        print(len(graph),len(parts),graph.size(),flush=True)
    save('lfr',rows)
    checks=[]
    for f in sorted((p0.repo/'result').glob('**/LFR*/**/data.npz')):
        d=np.load(f)
        c=d['true_labels'].reshape(-1)
        r=np.load(f'runs/lfr_{len(c)}.npz')
        z=r['C']
        checks.append(dict(file=str(f.relative_to(p0.repo)),n=len(c),partition=np.array_equal(c[:,None]==c,z[:,None]==z),adjacency=np.array_equal(d['true_adjacency'],r['A'])))
    save('archives',checks)
