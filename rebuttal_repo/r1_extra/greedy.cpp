#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
using U=uint64_t;
struct Block{int j;U bits;};
extern "C" void rankset(const U*x,int n,int m,int i,const int*par,int k,const int*cand,int nc,const double*lf,int mode,double*out){
 int w=(m+63)/64;
 vector<int> id(1<<k,-1);
 vector<vector<Block>> blocks;
 vector<int> counts;
 for(int l=0;l<m;l++){
  int j=l/64; U bit=U(1)<<(l%64); int g=0;
  for(int r=0;r<k;r++)g=2*g+bool(x[par[r]*w+j]&bit);
  if(id[g]<0){id[g]=counts.size();counts.resize(counts.size()+2);blocks.resize(counts.size());}
  int t=id[g]+bool(x[i*w+j]&bit);
  counts[t]++;
  auto& vec=blocks[t]; if(!vec.size()||vec.back().j!=j)vec.push_back({j,0});vec.back().bits|=bit;
 }
 vector<int> order(counts.size());vector<double> vals(counts.size());
 for(int q=0;q<nc;q++){
  const U* row=x+cand[q]*w;int used=0;double sum=0,pen=0;
  for(int g=0;g<(int)counts.size();g+=2){
   int first[2]={m,m},a[2][2]={};
   for(int y=0;y<2;y++){
    for(auto b:blocks[g+y]){
      U u=b.bits&row[b.j];a[1][y]+=__builtin_popcountll(u);
      if(!mode){
       U v=b.bits^u;
       if(u)first[1]=min(first[1],64*b.j+__builtin_ctzll(u));
       if(v)first[0]=min(first[0],64*b.j+__builtin_ctzll(v));
      }
    }
    a[0][y]=counts[g+y]-a[1][y];
   }
   for(int z=0;z<2;z++){
     int b=a[z][0],c=a[z][1],t=b+c;
     if(!t)continue;
     if(mode){
       if(b)sum+=b*log2(double(b)/t);
       if(c)sum+=c*log2(double(c)/t);
       pen+=.5*log2(t+1.);
     }else{
       int j=used++;
       while(j>0&&order[j-1]>first[z]){order[j]=order[j-1];vals[j]=vals[j-1];j--;}
       order[j]=first[z];vals[j]=(lf[b]+lf[c]-lf[t+1])*1.4426950408889634;
     }
   }
  }
  for(int j=0;j<used;j++)sum+=vals[j];
  out[q]=sum-pen;
 }
}
