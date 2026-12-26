/* AIR-A H1. Offline calculation only.
 * One reference range at 10 Hz. The controller does not receive plant truth.
 * Port of guarded.py and independent.py. SI except excess_g and loss_g_day.
 */
"use strict";

const AirHeight = (() => {
  const { abs, sqrt, min, max, exp } = Math;

  function choose(c,z,v,external,gain,sd,spent,direction,pause) {
    if (pause>0) return 0;
    const a=max(-c.accel_limit,min(c.accel_limit,external));
    const b=c.force*gain/c.mz, d=c.delay_samples*c.dt+c.tau, h=c.head;
    const e=z+v*h+.5*a*h*h, w0=v+a*h;
    const reserve=max(.28*b,b*c.brake_factor-abs(a));
    const stop=e+.5*w0*abs(w0)/reserve;
    let sign=direction;
    if (!direction) {
      if (abs(stop)<c.gate) return 0;
      sign=stop>0?1:-1;
    } else {
      if (spent*c.dt<c.min_pulse_s-1e-10) return sign;
      if (spent*c.dt>=c.max_pulse_s-1e-10) return 0;
    }
    const x=sign*z,w=sign*v,g=sign*a;
    if (!direction && sign*w0<-.5*c.min_speed && x<1.6*c.gate) return 0;
    if (!direction && g<0 && x+max(0,w)**2/(-2*g)<1.17*c.gate) return 0;
    if (sd>c.switch_gain && spent*c.dt>=c.early_width-1e-10 && w<.009 && sign*stop<1.3*c.gate) return 0;
    const bmax=b+c.uncertainty*sd*c.force/c.mz;
    let width;
    if (g<=0) width=(w+g*d+c.min_speed)/(bmax-g);
    else if (g>.88*b) width=(w+g*d+c.min_speed)/max(.2*b,bmax-g);
    else {
      const r=w+g*d, q=1-g/bmax, target=c.coast_target/(1+5*sd);
      const radicand=r*r-q*(w*w-2*g*(x+target));
      width=(r+sqrt(max(0,radicand)))/(bmax-g);
    }
    if (direction) return width>.5*c.dt?sign:0;
    return width<.5*c.min_pulse_s?0:sign;
  }

  function propagate(cov,q,h,X,Y) {
    const a=.5*h*h;
    const [p00,p01,p02,p03,p11,p12,p13,p22,p23,p33]=cov;
    const c0=p00+h*p01+a*p02+X*p03;
    const c1=p01+h*p11+a*p12+X*p13;
    const c2=p02+h*p12+a*p22+X*p23;
    const c3=p03+h*p13+a*p23+X*p33;
    const b1=p11+h*p12+Y*p13, b2=p12+h*p22+Y*p23, b3=p13+h*p23+Y*p33;
    cov[0]=c0+h*c1+a*c2+X*c3+q[0];
    cov[1]=c1+h*c2+Y*c3+q[1];
    cov[2]=c2+q[2];
    cov[3]=c3;
    cov[4]=b1+h*b2+Y*b3+q[4];
    cov[5]=b2+q[5];
    cov[6]=b3;
    cov[7]=p22+q[7];
    cov[8]=p23;
    cov[9]=p33+q[9];
  }

  function controller(c) {
    const h=c.dt, r=exp(-h/c.tau), i=c.tau*(1-r), j=c.tau*(h-i);
    const q=[h**5/20,h**4/8,h**3/6,0,h**3/3,h*h/2,0,h,0,0].map(x=>x*c.jerk**2);
    q[9]=c.gain_rate**2*h;
    const cov=[.01**2,0,0,0,c.sd_start**2,0,0,.004**2,0,c.gain_sd**2];
    let x=0,w=0,a=0,fe=0,g=1,direction=0,spent=0,pause=0;
    return (obs,commands,k) => {
      if (obs!==null) {
        const err=obs-x, d=1/(cov[0]+c.sigma**2);
        const [ax,aw,aa,ag]=cov;
        x+=ax*d*err;
        w+=aw*d*err;
        a+=aa*d*err;
        g+=ag*d*err;
        cov[0]-=ax*ax*d;
        cov[1]-=ax*aw*d;
        cov[2]-=ax*aa*d;
        cov[3]-=ax*ag*d;
        cov[4]-=aw*aw*d;
        cov[5]-=aw*aa*d;
        cov[6]-=aw*ag*d;
        cov[7]-=aa*aa*d;
        cov[8]-=aa*ag*d;
        cov[9]-=ag*ag*d;
      }
      const gain=min(2.2,max(.45,g));
      let impulse=fe*c.tau, moment=impulse*c.tau;
      for (let l=0;l<c.delay_samples;l++) {
        const m=k-c.delay_samples+l;
        if (m>=0) {
          impulse+=commands[m]*h;
          moment+=commands[m]*h*(c.tau+h*(l+.5));
        }
      }
      const sign=choose(c,x-moment*gain/c.mz,w+impulse*gain/c.mz,a,gain,sqrt(max(0,cov[9])),spent,direction,pause);
      pause=max(0,pause-1);
      if (direction&&!sign) pause=max(0,Math.round(c.lockout/h)-1);
      direction=sign;
      spent=sign?spent+1:0;
      commands[k]=-sign*c.force;
      const u=k>=c.delay_samples?commands[k-c.delay_samples]:0;
      const sx=(.5*h*h*u+(fe-u)*j)/c.mz;
      const sv=(h*u+(fe-u)*i)/c.mz;
      fe=u+(fe-u)*r;
      x+=h*w+.5*h*h*a+sx*g;
      w+=h*a+sv*g;
      propagate(cov,q,h,sx,sv);
    };
  }

  function step(x,t,p,u,dt,load) {
    const { gravity, lift_k, k_ref, cap, adiabatic }=labData.physics;
    const [z,v,delta,f]=x;
    const half=dt*.5, k=exp(-half/p.thrust_tau);
    const mid=u+(f-u)*k, final=u+(f-u)*k*k;
    function slope(time,speed,d,force) {
      const lift=.001*(p.excess_g-p.loss_g_day*time/86400)+lift_k*d;
      const rel=speed-p.draft;
      return [(gravity*lift-p.cd*k_ref*rel*abs(rel)+force+load)/p.mz,p.heat_w/cap+(adiabatic-p.gradient)*speed-d/p.heat_tau];
    }
    const [a1,d1]=slope(t,v,delta,f);
    const v2=v+half*a1;
    const [a2,d2]=slope(t+half,v2,delta+half*d1,mid);
    const v3=v+half*a2;
    const [a3,d3]=slope(t+half,v3,delta+half*d2,mid);
    const v4=v+dt*a3;
    const [a4,d4]=slope(t+dt,v4,delta+dt*d3,final);
    return [z+dt*(v+2*(v2+v3)+v4)/6,v+dt*(a1+2*(a2+a3)+a4)/6,delta+dt*(d1+2*(d2+d3)+d4)/6,final];
  }

  function simulate(p,force,challenge,enabled=true) {
    const c={...labData.controller,force};
    const h=c.dt,n=labData.noise.length;
    const commands=new Float64Array(n),rows=[];
    const ctl=controller(c);
    let x=[0,0,0,0], peak=0, starts=0, on=0, low=0, lowRun=0, cross=null;
    const gaps=[];
    let cutoff=false;
    for (let k=0;k<n;k++) {
      const t=k*h;
      const phase=Math.floor((k+300)/600);
      const offset=(k+300)%600;
      const load=challenge&&offset<40?.003*(phase%2?1:-1):0;
      const noRange=(challenge&&offset<10)||labData.draw[k]<p.missing;
      const obs=noRange?null:x[0]+p.bias+p.sensor_sd*labData.noise[k]+(challenge&&k>=n/2?.01:0);
      if (enabled) ctl(obs,commands,k);
      const actual=k>=p.delay_samples?commands[k-p.delay_samples]:0;
      const target=actual*p.scale*(challenge?(actual>0?1.08:.92):1);
      rows.push([t,...x,commands[k],obs,load]);
      if (commands[k]) {
        on++;
        if (!k || !commands[k-1]) starts++;
      }
      if (abs(x[3])<=force*.05) {
        low++;
        lowRun++;
      } else if (lowRun) {
        gaps.push(h*lowRun); lowRun=0;
      }
      for (let s=0;s<4;s++) x=step(x,t+s*h/4,p,target,h/4,load);
      peak=max(peak,abs(x[0]));
      if (cross===null && abs(x[0])>.1) cross=(k+1)*h;
      if (abs(x[0])>.4) { cutoff=true; break; }
    }
    if (lowRun) gaps.push(h*lowRun);
    gaps.sort((a,b)=>a-b);
    const m=gaps.length;
    const median=m?.5*(gaps[Math.floor(m/2)]+gaps[Math.floor((m-1)/2)]):0;
    const count=rows.length;
    rows.push([count*h,...x,null,null,null]);
    return {rows,peak,starts,low:100*low/count,duty:100*on/count,median,cross,cutoff,duration:count*h};
  }

  return {simulate};
})();
