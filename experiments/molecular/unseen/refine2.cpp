#include <cmath>
#include <algorithm>
#include <iostream>
#include <random>
#include <array>
#include <vector>
#include <fstream>
#include <numeric>
using namespace std;
struct Record{int a,b,k;};
const int M=1600;
vector<Record> paper[M];
vector<int> pub[M], adj[M];vector<pair<int,int>> pairs;
int which[M],D[M],n,m,k0,papers,mark[M],iteration,tot[10],test[10],A,B;
double top=-1e20;
mt19937 rng(42);
double rnd(){return uniform_real_distribution<double>(0.,1.)(rng);}
void update(int p,int sign){
 bool has=false;
 int fit=0;
 for(auto &r:paper[p]){
   int q=which[r.a]+which[r.b];
   if(q==0)fit++;
   if(q==2){test[r.k]+=sign;B+=sign;has=true;}
 }
 if(!has)A+=sign*fit;
}
double score(double factor){
 double l1=0;
 for(int k=0;k<10;k++)l1+=abs(test[k]-double(tot[k])*B/n)+50*max(0,20-test[k]);
 return A+B-4*l1-factor*max(0,abs(4*B-A-2)-2)-4*max(0,1100-B);
}
void evaluate(){
 if(B<1100||B>1461||A>4*B||4*B-A>4||*min_element(test,test+10)<20)return;
 double v=score(0.);
 if(v>top){
  top=v;
  ofstream f("chosen_nodes.txt");for(int j=0;j<m;j++)if(which[j])f<<j<<" ";f<<"\n";
  cout<<"score "<<top<<" train "<<A<<" test "<<B<<" strata";
  for(int j=0;j<10;j++)cout<<" "<<test[j];
  cout<<endl;
 }
}
int main(){
 cin>>n>>m>>papers;
 for(int i=0;i<n;i++){
  int a,b,p,k;cin>>a>>b>>p>>k;
  paper[p].push_back({a,b,k});pub[a].push_back(p);pub[b].push_back(p);
  adj[a].push_back(b);adj[b].push_back(a);tot[k]++;
 }
 for(int j=0;j<m;j++){
  for(auto a:{&pub[j],&adj[j]}){sort(a->begin(),a->end());a->erase(unique(a->begin(),a->end()),a->end());}
  for(auto v:adj[j])if(v>j)pairs.emplace_back(j,v);
 }
 vector<int> touch,change;int seen[M]={};
 for(int run=0;run<100;run++){
  A=B=0;fill(test,test+10,0);
  for(int j=0;j<m;j++)which[j]=rnd()<.31;
  if(run==0){ifstream f("molecule_set.txt");int tmp;fill(which,which+m,0);while(f>>tmp)which[tmp]=1;}
  for(int j=0;j<papers;j++)update(j,1);
  evaluate();
  int steps=72000;
  for(int t=0;t<steps;t++){
   iteration++;
   touch.clear();change.clear();
   double progress=double(t)/steps,T=38*pow(.002,progress),factor=.04+.25*progress+10*pow(progress,16);
   auto add=[&](int v){if(seen[v]!=iteration){seen[v]=iteration;change.push_back(v);}};
   int v=rng()%m; double u=rnd();
   if(u<.23){auto [a,b]=pairs[rng()%pairs.size()];add(a);add(b);}
   else if(u<.4){add(v);for(auto w:adj[v])if(adj[w].size()==1||rnd()<.66)add(w);}
   else{add(v); if(u<.62)add(rng()%m);}
   for(auto j:change)for(int p:pub[j])if(mark[p]!=iteration){mark[p]=iteration;touch.push_back(p);}
   double prev=score(factor);int oa=A,ob=B;array<int,10>old;copy(test,test+10,old.begin());
   for(auto p:touch)update(p,-1);
   for(int j:change)which[j]^=1;
   for(auto p:touch)update(p,1);
   double next=score(factor);
   evaluate();
   if(next<prev && rnd()>exp((next-prev)/T)){
     for(int j:change)which[j]^=1;
     A=oa;B=ob;copy(old.begin(),old.end(),test);
   }
  }
 }
}
