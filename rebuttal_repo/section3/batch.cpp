#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
using Word=uint64_t;
struct Group {int offset; Word bits;};
extern "C" void scores(const Word* x,int n,int m,int i,const int* parents,int k,
                       const double* logfac, bool sidn, double* out){
    const int width=(m+63)/64, groups=1<<k;
    std::vector<std::vector<Group>> masks(groups*2);
    std::vector<int> totals(2*groups);
    for(int l=0;l<m;l++){
        int block=l/64;
        Word bit=Word(1)<<(l%64);
        int state=0;
        for(int j=0;j<k;j++) if(x[parents[j]*width+block]&bit) state+=1<<j;
        int idx=state*2+bool(x[i*width+block]&bit);
        auto& pieces=masks[idx];
        if(pieces.empty()||pieces.back().offset!=block) pieces.push_back({block,0});
        pieces.back().bits|=bit;
        totals[idx]++;
    }
    std::vector<int> order(2*groups);
    std::vector<double> vals(2*groups);
    for(int cand=0;cand<n;cand++){
        const Word* row=x+cand*width;
        int used=0;
        double sum=0;
        for(int state=0;state<groups;state++){
            int count[2][2]={};
            int first[2]={m,m};
            for(int y=0;y<2;y++){
                int idx=2*state+y;
                for(auto piece:masks[idx]){
                    Word a=piece.bits&row[piece.offset];
                    count[1][y]+=__builtin_popcountll(a);
                    if(!sidn){
                        Word b=piece.bits^a;
                        if(a)first[1]=std::min(first[1],64*piece.offset+__builtin_ctzll(a));
                        if(b)first[0]=std::min(first[0],64*piece.offset+__builtin_ctzll(b));
                    }
                }
                count[0][y]=totals[idx]-count[1][y];
            }
            for(int z=0;z<2;z++){
                int a=count[z][0],b=count[z][1];
                if(!(a+b))continue;
                if(sidn){
                    double p=double(b)/(a+b);
                    if(a)sum-=double(a+b)/m*(1-p)*std::log2(1-p);
                    if(b)sum-=double(a+b)/m*p*std::log2(p);
                }else{
                    int j=used++;
                    while(j>0 && order[j-1]>first[z]){
                        order[j]=order[j-1];
                        vals[j]=vals[j-1];
                        j--;
                    }
                    order[j]=first[z];
                    vals[j]=(logfac[a]+logfac[b]-logfac[a+b+1])*1.4426950408889634;
                }
            }
        }
        for(int j=0;j<used;j++)sum+=vals[j];
        out[cand]=sidn?2*sum+std::log2(m)*2*groups/m:sum;
    }
}
