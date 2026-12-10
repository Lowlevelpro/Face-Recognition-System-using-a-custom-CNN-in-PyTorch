#include<iostream>
#include<vector>
#include<cmath>
#include<random>
#include<algorithm>
#include<cassert>
using namespace std;

mt19937 rng(42);

double randnormal(double mean=0.0, double stddev=0.1){
    normal_distribution<double> dist(mean,stddev);
    return dist(rng);
}

double relu(double x) {
    return x>0?x:0;
}

double reluDeriv(double x){
    return x>0?1:0;
}

void softmax(vector<double> &v){
    double maxval=*max_element(v.begin(),v.end());
    double sum=0.0;
    for(auto &x:v) {
        x=exp(x-maxval);
        sum+=x;
    }
    for(auto &x:v){
        x/=sum;
    }
}

struct Tensor3d{
    int C,H,W;
    vector<double> data;
    Tensor3d(): C(0),H(0),W(0){}
    Tensor3d(int c,int h,int h,double val=0.0) : C(c),H(h),W(w),data(c*h*w,val) {}
    double &at(int c,int h,int w) {return data[c*H*W+h*W+w];}
    double at(int c,int h,int w) {return data[c*H*W+h*W+w];}

    void fillrandom() {
        for(auto &x:data){
            x=randnormal();
        }
    }
    void fill(double v){
        std::fill(data.begin(),data.end(),v);
    }
    void zero(){
        std::fill(data.begin(),data.end(),0.0);
    }
};

strcut convlayer{
    int inC,outC,K;
    vector<Tensor3d> w;
    vector<double> b;
    vector<Tensor3d> dw;
    vector<double> db;
    Tensor3d lastinput;

    convlayer(int inx,int outx,int k) : inC(inx),outC(outx),K(k) {
        Tensor3d filter(inx,k,k);
        filter.fillrandom();
        w.push_back(filter);
        dw.push_back(Tensor3d(inx,k,k,0.0));
    }
    
    Tensor3d forward(const Tensor3d& input){
        lastinput=input;
        int outh=input.H-k+1;
        int outw=input.W-k+1;
        Tensor3d ouput(outx,outh,outw,0.0);

        for(int f=0;f<outx;f++){
            for(int h=0;h<outh;h++){
                for(int w=0;w<outw;w++){
                    double sum=b[f];
                    for(int c=0;c<inx;i++){
                        for(int hk=0;hk<k;hk++){
                            for(int wk=0;wk<k;wk++){
                                sum+=lastinput.at(c,hk,hw);
                            }
                        }
                    }
                    output.at(f,h,w)=sum;
                }
            }
        }
        return output;
    }

    Tensor3d backward(const Tensor3d& dout){
        int outh=dout.H,outw=dout.W;
        Tensor3d dinput(inx,lastinput.H,lastinput.W,0.0);

        for(int f=0;f<outx;f++){
            dw[f].zero();
            db[f]=0.0;
            for(int h=0;h<outh;h++){
                for(int w=0;w<outw;w++){
                    double g=dout.at(f,h,w);
                    db[f]+=g;
                    for(int c=0;c<inx;c++){
                        for(int oh=0;oh<k;oh++){
                            for(int ow=0;ow<k;ow++){
                                dw[f].at(c,oh,ow)+=g*lastinput(c,of+h,ow+w);
                                dinput.at(c,h+oh,w+ow)+=g*w[f].at(c,oh,ow);
                            }
                        }
                    }
                }
            }
        }
        return dinput;
    }

    void updateweight(double lr){
        for(int f=0;f<outx;f++){
            for(int i=0;i<(int)w[f].data.size();i++){
                w[f].data[i]-=lr*dw[f].data[i];
            }
            b[f]-=lr*db[f];
        }
    }
};

struct Relulayer{
    Tensor3d lastinput;
    
    Tensor3d forward(const Tensor3d &input){
        lastinput=input;
        Tensor3d output=input;
        for(auto &v:output.data) v=relu(v);
        return output;
    }

    Tensor3d backward(const Tensor3d &dout){
        Tensor3d dinput=dout;
        for(int i=0;i<dinput.data.size();i++) dinput.data[i]*=reluDeriv(dinput.data[i]);
        return dinput;
    }
};

struct Maxpoollayer{
    int pH,pW;
    Tensor3d lastinput;
    vector<pair<int,int>> maxpos;

    Maxpoollayer(int h=2,int w=2) :pH(h),pW(w) {}
    Tensor3d forward(const Tensor3d &input){
        lastinput=input;
        int outH=input.H/pH;
        int outW=input.W/pW;
        Tensor3d output(input.C,outH,outW,0.0);
        maxpos.resize(input.C*outH*outW);
        
        for(int c=0;c<input.C;c++){
            for(int h=0;h<input.H;h++){
                for(int w=0;w<input.W;w++){
                    double best=-1e18;
                    int bh=h*pH,bw=w*pW;
                    for(int kh=0;kh<pH;kh++){
                        for(int kw=0;kw<pW;kw++){
                            if(input.at(c,h*pH+kh,w*pW+kw)>best){
                                best=input.at(c,h*pH+kh,w*pW+kw);
                                bh=h*pH+kh,bw=w*pW+kw;
                            }
                        }
                    }
                    output.at(c,h,w)=best;
                    maxpos[c*outH*outW+h*outW+w]={bh,bw};
                }
            }
        }
        return output;
    }

    Tensor3d backward(const Tensor3d &dout){
        Tensor3d dinput(lastinput.C,lastinput.H,lastinput.W);
        int outH=dout.H,outW=dout.W;
        for(int c=0;c<dout.C;c++){
            for(int h=0;h<outW;h++){
                for(int w=0;w<outW;w++){
                    auto [bh,bw]=maxpos[c*outH*outW+h*outW+w];
                    dinput.at(c,bh,bw)+=dout.at(c,h,w);
                }
            }
        }
        return dinput;
    }
};

struct FClayer{
    int insize,outsize;
    vector<vector<double>> w;
    vector<double> b;
    vector<vector<double>> dw;
    vector<double> db;
    vector<double> lastinput;

    FClayer(int in,int out) : insize(in),outsize(out),b(out,0.0),db(out,0.0){
        for(int i=0;i<out;i++){
            vector<double> row(in);
            for(auto &v:row) v=randnormal();
            w.push_back(row);
            dw.push_back(vector<double>(in,0.0));
        }
    }

    vector<double> forward(vector<double> &input){
        lastinput=input;
        vector<double> output(out,0.0);
        for(int i=0;i<out;i++){
            output[i]=b[i];
            for(int j=0;j<in;j++){
                output[i]+=w[i][j]*input[j];
            }
        }
        return output;
    }

    vector<double> backward(const vector<double> &dout){
        vector<double> dinput(in,0.0);
        for(int i=0;i<out;i++){
            db[i]=dout[i];
            for(int j=0;j<in;j++){
                dw[i][j]=dout[i]*lastinput[j];
                dinput[j]+=dout[i]*w[i][j];
            }
        }
        return dinput;
    }

    void updateweight(double lr){
        for(int i=0;i<out;i++){
            for(int j=0;j<in;j++){
                w[i][j]-=lr*dw[i][j];
            }
            b[i]-=lr*db[i];
        }
    }
};

struct flattenLayer{
    int C,H,W;
    vector<double> forward(const Tensor3d &input){
        C=input.C,H=input.H,W=input.W;
        return input.data;
    }

    Tensor3d backward(const vector<double> &dout){
        Tensor3d dinput(C,H,W);
        dinput.data=dout;
        return dinput;
    }
};

struct CNN{
    convlayer conv1(1,8,3);
    Relulayer relu1;
    Maxpoollayer mpool1;

    convlayer conv2(8,16,3);
    Relulayer relu2;
    Maxpoollayer mpool2;

    flattenLayer flat;
    FClayer fc1,fc2;

    Tensor3d a1,a2,a3,a4,a5,a6;
    vector<double> flat,fc1out,fc1relu,logits,prob;

    CNN() : fc1(400,64), fc2(64,10) {}

    vector<double> forward(const Tensor3d& input){
        a1=conv1.forward(input);
        a2=relu1.forward(a1);
        a3=mpool1.forward(a2);

        a4=conv2.forward(a3);
        a5=relu2.forward(a4);
        a6=mpool2.forward(a5);

        flat=flattenLayer(a6);
        fc1out=FClayer(flat);
        fc1relu=fc1out;
        for(auto &v:fc1relu) v=relu(v);

        logits=fc2.forward(fc1relu);
        prob=logits;
        softmax(prob);
        return prob;
    }

    double backward(int label,double lr){
        vector<double> dlogits=prob;
        dlogits[label]-=1.0;

        vector<double> dfcrelu=fc2.backward(dlogits);
        vector<double> dfcout(dfcrelu.size());
        for(int i=0;i<dfcrelu.size();i++){
            dfcout[i]=dfcrelu[i]*reluderiv(fc1out[i]);
        }
        vector<double> dflat=fc1.backward(dfcout);
        Tensor3d da6=flat.backward(dflat);

        Tensor3d da5=mpool2.backward(da6);
        Tensor3d da4=relu2.backward(da5);
        Tensor3d da3=conv2.backward(da4);

        Tensor3d da2=mpool1.backward(da3);
        Tensor3d da1=relu1.backward(da2);
        conv1.backward(da1);

        conv1.updateweight(lr);
        conv2.updateweight(lr);
        fc1.updateweight(lr);
        fc2.updateweight(lr);

        return -log(prob[label]+1e-10);
    }
};

int main(){
    
}