// Binary parent-state counts in first-seen order, matching TWIND.fast_score.
#include <vector>
#include <cmath>
extern "C" double score(const unsigned char* x, int m, int target, int k,
                        const int* parents, const double* lf) {
    static thread_local std::vector<int> state, count, seen;
    state.resize(m);
    seen.resize(m);
    count.resize(2<<k);
    const auto* y=x+m*target;
    const auto* first=x+m*parents[0];
    for(int i=0;i<m;i++) state[i]=first[i];
    for(int j=1;j<k;j++){
        const auto* col=x+m*parents[j];
        for(int i=0;i<m;i++) state[i]+=col[i]<<j;
    }
    int used=0;
    for(int i=0;i<m;i++){
        int b=2*state[i];
        if(count[b]+count[b+1]==0) seen[used++]=b;
        count[b+y[i]]++;
    }
    double result=0;
    for(int j=0;j<used;j++){
        int b=seen[j], n=count[b], l=count[b+1];
        result+=(lf[n]+lf[l]-lf[n+l+1])*1.4426950408889634;
        count[b]=count[b+1]=0;
    }
    return result;
}
