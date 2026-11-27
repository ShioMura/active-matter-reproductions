// Reuse all transition and checkpoint code from the original published implementation.
#define main full_observable_simulator
#include "model.cpp"
#undef main
#include <cstdlib>
int count_f4(const Model& m) {
    int full=0;
    for(int p=0;p<N;p++){
        const auto &adj=m.nbr[m.pos[p]];
        full+=(m.occ[adj[0]]>=0 && m.occ[adj[1]]>=0 && m.occ[adj[2]]>=0 && m.occ[adj[3]]>=0);
    }
    return full;
}
int main(int argc,char**argv){
    if(argc!=6)return 2;
    const string init=argv[1];const int seed=stoi(argv[2]),begin=stoi(argv[3]),end=stoi(argv[4]);
    const fs::path dir=argv[5];fs::create_directories(dir);
    check(begin%2500==0 && end%2500==0 && end>begin);
    const auto start=chrono::steady_clock::now();const auto cpu=clock();
    Model m(init,seed);int rate=m.rate10(),sample=0;
    double last=0,next=10./rate;uint64_t events=0;
    if(begin>0){restore(m,dir/("state_"+to_string(begin)),last,next,sample,events);rate=m.rate10();}
    check(sample==begin);
    const auto path=dir/("block_"+to_string(end)+".csv");
    ofstream f(path.string()+".tmp");f<<"start,stop,n_samples,sum_fully_surrounded\n";
    int64_t sum=0;
    for(;sample<end;sample+=10){
        while(next<=sample){m.step(rate);events++;last=next;rate=m.rate10();next=last+10./rate;}
        sum+=count_f4(m);
        if((sample+10)%2500==0){f<<sample+10-2500<<","<<sample+10<<",250,"<<sum<<"\n";sum=0;}
    }
    m.audit();f.close();check(bool(f));
    checkpoint(m,dir/("state_"+to_string(end)),last,next,end,events);
    fs::rename(path.string()+".tmp",path);
    ofstream log(dir/("cost_"+to_string(end)+".txt"));
    log<<setprecision(12)<<double(clock()-cpu)/CLOCKS_PER_SEC<<" "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<" "<<events<<"\n";
    return 0;
}
