#include <type_traits>
// Whitelam single-point protocol v1. Build with g++ -O3 -std=c++17.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
constexpr int L=LATTICE_SIZE,M=L*L,N=PARTICLE_COUNT;
// Weights in exact rational multiples of a tenth. Keep the original RNG
// distribution type whenever the full event-rate sum fits into a 32-bit int.
using Rate = std::conditional_t<(1LL*N*(FWD_WEIGHT+32LL*UNIT_WEIGHT)<2147483647LL),int,int64_t>;
constexpr Rate unit=UNIT_WEIGHT;
constexpr array<Rate,4> weight={FWD_WEIGHT,10*unit,10*unit,10*unit};
constexpr double slab=REFERENCE_SLAB;
int rectangle_site(int p,int n){
    const int width=min(L,max(1,int(lround(sqrt(1.25*n)))));
    const int height=(n+width-1)/width;
    return ((L-height)/2+p/width)*L+(L-width)/2+p%width;
}
using RNG=mt19937_64;
void check(bool ok){if(!ok)throw runtime_error("simulation invariant failed");}
struct Model {
    vector<array<int,4>> nbr = vector<array<int,4>>(M);
    vector<int> occ = vector<int>(M);
    vector<int> pos = vector<int>(N), heading = vector<int>(N);
    array<vector<int>,4> eligible;
    vector<array<int,4>> index = vector<array<int,4>>(N);
    RNG rng;
    int population;
    Model(string init,int seed,int n=N):population(n){
        for(int i=0;i<M;i++){int y=i/L,x=i%L;nbr[i]={y*L+(x+1)%L,((y+1)%L)*L+x,y*L+(x+L-1)%L,((y+L-1)%L)*L+x};}
        seed_seq init_seed{seed,0},dyn_seed{seed,1};RNG setup(init_seed);rng.seed(dyn_seed);
        vector<int> sites(M);iota(sites.begin(),sites.end(),0);
        if(init=="random")shuffle(sites.begin(),sites.end(),setup);
        std::fill(occ.begin(),occ.end(),-1);
        for(int p=0;p<n;p++){
            int s=sites[p];
            if(init=="rectangle")s=rectangle_site(p,n);
            if(init=="stripe")s=p;
            pos[p]=s;occ[s]=p;heading[p]=uniform_int_distribution<int>(0,3)(setup);index[p].fill(-1);
        }
        for(int p=0;p<n;p++)refresh(p);
    }
    void update(int p,int d){
        auto &ids=eligible[d];int &k=index[p][d];
        bool allowed=occ[nbr[pos[p]][(heading[p]+d)&3]]<0;
        if(allowed && k<0){k=ids.size();ids.push_back(p);}
        if(!allowed && k>=0){int last=ids.back();ids[k]=last;index[last][d]=k;ids.pop_back();k=-1;}
    }
    void refresh(int p){for(int d=0;d<4;d++)update(p,d);}
    Rate rate10()const{
        Rate sum=2*unit*population;
        for(int d=0;d<4;d++)sum+=weight[d]*eligible[d].size();
        return sum;
    }
    void changed_site(int s){
        for(int a=0;a<4;a++){int p=occ[nbr[s][a]];if(p>=0)update(p,((a+2)-heading[p]+4)&3);}
    }
    void step(Rate total){
        Rate draw=uniform_int_distribution<Rate>(0,total-1)(rng);
        if(draw<2*unit*population){
            int turn=static_cast<int>(draw/unit);int p=turn/2;heading[p]=(heading[p]+(turn%2?1:3))&3;refresh(p);return;
        }
        draw-=2*unit*population;
        for(int d=0;d<4;d++){
            Rate w=eligible[d].size()*weight[d];
            if(draw>=w){draw-=w;continue;}
            int p=eligible[d][draw/weight[d]],old=pos[p],dest=nbr[old][(heading[p]+d)&3];
            occ[old]=-1;occ[dest]=p;pos[p]=dest;refresh(p);changed_site(old);changed_site(dest);return;
        }
        throw runtime_error("invalid event");
    }
    void audit()const{
        check(count_if(occ.begin(),occ.end(),[](int p){return p>=0;})==population);
        Rate rate=2*unit*population;
        for(int p=0;p<population;p++){
            check(occ[pos[p]]==p);
            for(int d=0;d<4;d++){
                bool allow=occ[nbr[pos[p]][(heading[p]+d)&3]]<0;
                int k=index[p][d];check(allow==(k>=0));
                if(allow){check(eligible[d].at(k)==p);rate+=weight[d];}
            }
        }
        check(rate==rate10());
    }
};
struct Measures{
    int surrounded=0;
    double slow=0;
    array<int,26> h{};
    Measures(const Model &m){
        vector<int> horizontal(M);
        array<int,L> cols{},rows{};
        for(int p=0;p<m.population;p++){
            int s=m.pos[p];bool full=true;
            for(int j:m.nbr[s])if(m.occ[j]<0)full=false;
            surrounded+=full;cols[s%L]++;rows[s/L]++;
        }
        double power=0;
        for(auto counts:{cols,rows}){
            double re=0,im=0;
            for(int x=0;x<L;x++){
                double a=2*acos(-1.)*x/L;re+=counts[x]*cos(a);im+=counts[x]*sin(a);
            }
            power+=re*re+im*im;
        }
        slow=power/(2*M);
        for(int y=0;y<L;y++)for(int x=0;x<L;x++){
            int sum=0;for(int j=0;j<5;j++)sum+=m.occ[y*L+(x+j)%L]>=0;
            horizontal[y*L+x]=sum;
        }
        for(int y=0;y<L;y++)for(int x=0;x<L;x++){
            int sum=0;for(int j=0;j<5;j++)sum+=horizontal[((y+j)%L)*L+x];
            h[sum]++;
        }
        check(accumulate(h.begin(),h.end(),0)==M);
        int64_t first=0;for(int k=0;k<=25;k++)first+=int64_t(k)*h[k];check(first==25LL*m.population);
    }
};
void tests(){
    Model isolated("stripe",9,1);check(isolated.rate10()==weight[0]+32*unit);for(auto &pool:isolated.eligible)check(pool.size()==1);
    Model stripe("stripe",17);Measures s(stripe);check(abs(s.slow-slab)<1e-6);
    Model rect("rectangle",42);rect.audit();
    if constexpr(L==100 && N==2000){
        check(s.surrounded==18*L && s.h[0]==76*L && s.h[25]==16*L);
        check(Measures(rect).surrounded==38*48);
    }
    for(string init:{"random","rectangle"}){
        Model m(init,37);for(int i=0;i<3000;i++){if(i%5==0)m.audit();m.step(m.rate10());}m.audit();
    }
}
void snapshot(const Model&m,fs::path file){ofstream f(file,ios::binary);for(int p:m.occ){int8_t value=p<0?-1:m.heading[p];f.write((char*)&value,1);}check(bool(f));}
// At measurement boundaries the event has not been drawn. Its conditional draw remains in RNG.
void checkpoint(const Model&m,fs::path file,double last,double next,int next_sample,uint64_t events){
    fs::path tmp=file;tmp+=".tmp";ofstream f(tmp);f<<setprecision(17)<<last<<" "<<next<<" "<<next_sample<<" "<<events<<"\n"<<m.rng<<"\n";
    for(int p=0;p<N;p++)f<<m.pos[p]<<" "<<m.heading[p]<<"\n";
    for(auto &pool:m.eligible){f<<pool.size();for(int p:pool)f<<" "<<p;f<<"\n";}
    f.close();check(bool(f));fs::rename(tmp,file);
}
void restore(Model&m,fs::path file,double &last,double &next,int &sample,uint64_t &events){
    ifstream f(file);f>>last>>next>>sample>>events>>m.rng;std::fill(m.occ.begin(),m.occ.end(),-1);
    for(int p=0;p<N;p++){f>>m.pos[p]>>m.heading[p];m.occ[m.pos[p]]=p;m.index[p].fill(-1);}
    for(int d=0;d<4;d++){size_t n=0;f>>n;m.eligible[d].resize(n);for(size_t k=0;k<n;k++){int p;f>>p;m.eligible[d][k]=p;m.index[p][d]=k;}}
    check(bool(f));m.audit();
}
int main(int argc,char**argv){
    if(argc==2 && string(argv[1])=="test"){tests();cout<<"All simulation checks passed\n";return 0;}
    if(argc<5)return 2;
    string init=argv[1];int seed=stoi(argv[2]),end=stoi(argv[3]);fs::path dir=argv[4];fs::create_directories(dir);
    clock_t cpu=clock();auto wall=chrono::steady_clock::now();
    Model m(init,seed);Rate rate=m.rate10();double last=0,next=(10.*unit)/rate;int sample=0;uint64_t events=0;
    bool resume=argc>5 && string(argv[5])=="resume";
    if(resume){restore(m,dir/"checkpoint",last,next,sample,events);rate=m.rate10();}
    fs::path csv=dir/"trace.csv";
    if(resume){ // remove uncheckpointed rows, if interrupted after an earlier checkpoint
        ifstream src(csv);ofstream tmp(dir/"trace.tmp");string row;
        while(getline(src,row)){if(row.rfind("time",0)==0 || stoi(row)<sample)tmp<<row<<"\n";}
        tmp.close();fs::rename(dir/"trace.tmp",csv);
    }
    ofstream f(csv,resume?ios::app:ios::trunc);f<<setprecision(16);
    if(!resume){f<<"time,events,f4,S_low,X";for(int k=0;k<=25;k++)f<<",h"<<k;f<<"\n";}
    for(;sample<=end;sample+=10){
        while(next<=sample){m.step(rate);events++;last=next;rate=m.rate10();next=last+(10.*unit)/rate;}
        Measures obs(m);
        f<<sample<<","<<events<<","<<double(obs.surrounded)/N<<","<<obs.slow<<","<<obs.slow/slab;
        for(int h:obs.h)f<<","<<h;
        f<<"\n";
        if(sample%500==0 || sample==100 || sample==end){
            m.audit();snapshot(m,dir/("t"+to_string(sample)+".i8"));
            f.flush();checkpoint(m,dir/"checkpoint",last,next,sample+10,events);
        }
    }
    f.close();check(bool(f));
    ofstream log(dir/"timing.txt",ios::app);
    log<<setprecision(10)<<end<<" "<<events<<" "<<double(clock()-cpu)/CLOCKS_PER_SEC<<" "<<chrono::duration<double>(chrono::steady_clock::now()-wall).count()<<"\n";
}
