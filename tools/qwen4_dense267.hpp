// Use the original dispatch and numeric oracle in qwen4_narrow_check.cpp.
int main() {
    check(bits<std::array<uint8_t,4>>(uint32_t(1))[0] == 1);
    schedules("default");
    int rows = 0, outputs = 0, exact = 0;
    for (int type : formats) for (int k : {2048,4096}) {
        for (int t = 1; t <= 4; ++t) {
            // All 24 reachable specializations, including T=3 padding
            // and repeated passes. Avoid the known Q5_K unpaired tail.
            for (int n : {1024,2048}) {
                const Plan a = dispatch(false,type,k,n,t);
                const Plan b = dispatch(true,type,k,n,t);
                check(a.tp==b.tp && a.pr==b.pr && a.dp==b.dp && a.wk==b.wk && a.lb==b.lb);
                check(a.blocks==b.blocks && a.bytes==b.bytes && a.run!=b.run);
                check(a.wk==1 || n%(2*a.pr)==0);
                const bool integer = type==8 && n==2048;
                Inputs in(a,k,n,t,integer);
                const auto ref=evaluate(a,in,k,n,t);
                const auto trial=evaluate(b,in,k,n,t);
                check(ref.work.dots==trial.work.dots && ref.work.loads==trial.work.loads &&
                      ref.work.shared_writes==trial.work.shared_writes);
                for (int c=0;c<t;++c) for (int r=0;r<n;++r) {
                    const float got=trial.y[c*n+r];
                    check(bits<uint32_t>(got)==bits<uint32_t>(ref.y[c*n+r]));
                    if (integer) {
                        int sum=0;
                        for (int i=0;i<k;++i) sum+=x_value(c,i)*w_value(r,i);
                        check(got==float(sum));
                        ++exact;
                    }
                    ++outputs;
                }
                ++rows;
            }
        }
    }
    const Plan p=dispatch(true,13,4096,1024,4);
    Inputs in(p,4096,1024,4,false);
    const auto ref=evaluate(p,in,4096,1024,4);
    wrong267=true;
    const auto bad=evaluate(p,in,4096,1024,4);
    int changed=0;
    for (size_t i=0;i<ref.y.size();++i)
        changed+=bits<uint32_t>(ref.y[i])!=bits<uint32_t>(bad.y[i]);
    check(rows==64 && outputs==245760 && exact==40960 && changed>0);
    std::printf("PASS  dense267 %d shapes, %d identical FP32 outputs, %d integer references, %d errors detected\n",
                rows, outputs, exact, changed);
}
