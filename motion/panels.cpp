// Constant-panel Laplace integrals over mirrored triangles. SI units.
// All panels and targets are in the positive octant. The three reflection
// planes diagonalize the six added inertia modes. No rotation of mesh normals
// is needed: reflect the evaluation point instead of reflecting each source.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

struct Vec {
    double x,y,z;
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k) const {return {x*k,y*k,z*k};}
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    double dot(Vec b) const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double norm() const {return std::sqrt(dot(*this));}
};

struct Panel {
    std::array<Vec,3> a,edge_normal;
    std::array<double,3> length;
    Vec normal;
    double area2;
    Panel(const double *s) {
        for (int j=0;j<3;++j) a[j]={s[3*j],s[3*j+1],s[3*j+2]};
        normal=(a[1]-a[0]).cross(a[2]-a[0]);
        area2=normal.norm();
        normal=normal*(1./area2);
        for (int j=0;j<3;++j) {
            Vec u=a[(j+1)%3]-a[j];
            length[j]=u.norm();
            edge_normal[j]=u.cross(normal)*(1./length[j]);
        }
    }

    // S = integral(1/r), W = signed solid angle, without 1/(4 pi).
    // For a collocation point in a panel, the double layer uses the
    // principal value on the plane. The jump of 1/2 is handled separately.
    std::array<double,2> pair(Vec p,bool self=false) const {
        const Vec a0=a[0]-p,a1=a[1]-p,a2=a[2]-p;
        double r0=a0.norm(),r1=a1.norm(),r2=a2.norm();
        const double h=self ? 0. : a0.dot(normal);
        double angle=0.;
        if(std::abs(h)>2.e-14*std::max({r0,r1,r2})){
            double d=r0*r1*r2+a0.dot(a1)*r2+a1.dot(a2)*r0+a2.dot(a0)*r1;
            angle=2*std::atan2(h*area2,d);
        }
        auto edge=[&](int i, const Vec &u,double r){
            double v=u.dot(edge_normal[i]);
            double gap=r-length[i];
            // A target on a distant edge extension contributes exactly zero.
            if(std::abs(v)<2.e-15*r) return 0.;
            return v*std::log1p(2*length[i]/gap);
        };
        double s=edge(0,a0,r0+r1)+edge(1,a1,r1+r2)+edge(2,a2,r2+r0);
        return {s-h*angle,angle};
    }
};

extern "C" int octant_assembly(int count,int modes,const int *which,const double *vertices,
                               const double *centres,const double *flux,
                               double *systems,double *rhs,double *error) {
    constexpr double factor=0.079577471545947667884;
    const std::size_t n=static_cast<std::size_t>(count);
    std::vector<Panel> panels;
    panels.reserve(n);
    for(std::size_t j=0;j<n;++j) panels.emplace_back(vertices+9*j);
    double max_error=0.;
    for(std::size_t i=0;i<n;++i){
        double sum=0.;
        for(int ix:{1,-1})for(int iy:{1,-1})for(int iz:{1,-1}) {
            const int parity[]={ix,iy,iz,iy*iz,iz*ix,ix*iy};
            Vec p={ix*centres[i*3],iy*centres[i*3+1],iz*centres[i*3+2]};
            for(std::size_t j=0;j<n;++j) {
                auto pair=panels[j].pair(p,i==j && ix==1 && iy==1 && iz==1);
                if(!std::isfinite(pair[0])||!std::isfinite(pair[1])||pair[0]<=0) return 1;
                sum+=pair[1];
                for(int k=0;k<modes;++k) {
                    const double f=parity[which[k]]*factor;
                    systems[(k*n+i)*n+j]+=f*pair[1];
                    rhs[k*n+i]-=f*pair[0]*flux[k*n+j];
                }
            }
        }
        for(int k=0;k<modes;++k)systems[(k*n+i)*n+i]+=.5;
        max_error=std::max(max_error,std::abs(sum*factor-.5));
    }
    *error=max_error;
    return 0;
}

// Single-layer Galerkin integrals for a continuous potential jump. For each
// target triangle integrate S exactly over each source, by quadrature over
// the target. An octant's eight reflected values are transformed to parity
// blocks via the Walsh transform. Each entry subsequently gets symmetrized.
extern "C" int galerkin_layer(int count,int quadrature,int planes,
                              const double *vertices,const double *area,
                              const double *samples,const double *weights,
                              double *blocks) {
    constexpr double factor=0.079577471545947667884;
    const std::size_t n=static_cast<std::size_t>(count);
    std::vector<Panel> patches;
    patches.reserve(n);
    for(std::size_t j=0;j<n;++j) patches.emplace_back(vertices+9*j);
    for(std::size_t i=0;i<n;++i) {
        for(std::size_t j=0;j<n;++j) {
            double img[8]={};
            for(int r=0;r<8;++r) {
                if(r&planes)continue;
                double signx=r&1 ? -1. : 1.;
                double signy=r&2 ? -1. : 1.;
                double signz=r&4 ? -1. : 1.;
                double integral=0.;
                for(int q=0;q<quadrature;++q) {
                    const double *s=samples+3*(quadrature*i+q);
                    Vec p={signx*s[0],signy*s[1],signz*s[2]};
                    integral+=weights[q]*patches[j].pair(p,i==j && r==0)[0];
                }
                if(!std::isfinite(integral)||integral<=0.)return 1;
                img[r]=area[i]*integral*factor;
            }
            for(int bit=1;bit<8;bit*=2)for(int mask=0;mask<8;++mask) {
                if(mask&bit)continue;
                double u=img[mask],v=img[mask+bit];
                img[mask]=u+v;
                img[mask+bit]=u-v;
            }
            for(int k=0;k<8;++k)blocks[(k*n+i)*n+j]=img[k];
        }
    }
    return 0;
}


// Velocity induced by constant surface vortex strength on every triangle.
// gamma contains a vector per triangle and per input mode. Evaluate strictly
// away from vortex-sheet edges. There is no singularity regularization.
extern "C" int sheet_velocity(int count,int modes,int probes,
                              const double *vertices,const double *gamma,
                              const double *targets,double *values) {
    constexpr double factor=0.079577471545947667884;
    std::vector<Panel> patches;
    patches.reserve(count);
    for(int j=0;j<count;++j) patches.emplace_back(vertices+9*j);
    for(int q=0;q<probes;++q){
        Vec p={targets[3*q],targets[3*q+1],targets[3*q+2]};
        for(int j=0;j<count;++j) {
            const Panel &t=patches[j];
            const Vec a=t.a[0]-p,b=t.a[1]-p,c=t.a[2]-p;
            double ra=a.norm(),rb=b.norm(),rc=c.norm();
            double h=a.dot(t.normal);
            double angle=0.;
            if(std::abs(h)>2.e-14*std::max({ra,rb,rc})) {
                angle=2*std::atan2(h*t.area2,ra*rb*rc+a.dot(b)*rc+b.dot(c)*ra+c.dot(a)*rb);
            }
            Vec v=t.normal*(-angle);
            const double rr[]={ra+rb,rb+rc,rc+ra};
            for(int e=0;e<3;++e) {
                double d=rr[e]-t.length[e];
                if(d<=1.e-14*rr[e])return q+1;
                v=v+t.edge_normal[e]*std::log1p(2*t.length[e]/d);
            }
            for(int k=0;k<modes;++k) {
                const double *g=gamma+3*(j*modes+k);
                Vec u=Vec{g[0],g[1],g[2]}.cross(v)*factor;
                double *out=values+3*(q*modes+k);
                out[0]+=u.x;out[1]+=u.y;out[2]+=u.z;
            }
        }
    }
    return 0;
}

