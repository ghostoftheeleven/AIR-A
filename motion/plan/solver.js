/* Independent evaluator. SI units and right-handed body axes. */
const M1 = ((D) => {
  const {min,max,abs,sqrt,sin,cos,atan2,PI,hypot,ceil} = Math;
  const rad = PI/180;
  const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
  const rotate = (p,a) => [p[0]*cos(a)+p[1]*sin(a),p[1]*cos(a)-p[0]*sin(a)];
  const halfY = max(...D.shape.map(q=>q[1]));

  function sectorMax(x,y,l,h) {
    const t=atan2(y,x);
    return t+2*PI*ceil((l-t)/(2*PI))<=h ? hypot(x,y):
      max(x*cos(l)+y*sin(l),x*cos(h)+y*sin(h));
  }

  function space(p) {
    const curved=p.kind==='arc';
    const a=curved?abs(p.arc)*rad/2:0, b=p.orientation*rad;
    const points=(curved?[0]:[-p.length/2,p.length/2])
      .flatMap(off=>D.shape.map(([x,y])=>[x+off,p.radius+y]));
    const [right,left,top,bottom]=[[1,0],[-1,0],[0,1],[0,-1]].map(([i,j])=>
      max(p.reference,...points.map(([x,y])=>sectorMax(i*x+j*y,i*y-j*x,b-a,b+a))));
    const w=p.centered?2*max(right,left):right+left;
    const h=p.centered?2*max(top,bottom):top+bottom;
    const gx=(p.width-w)/2, gy=(p.depth-h)/2, gz=min(p.height-p.level,p.level)-D.half;
    const gi=p.radius-halfY-p.reference;
    return {width_m:w+2*p.allowance,depth_m:h+2*p.allowance,
      gap_x_m:gx,gap_y_m:gy,gap_z_m:gz,reference_gap_m:gi,
      offset_x_m:p.centered?0:(left-right)/2,offset_y_m:p.centered?0:(bottom-top)/2,
      meets_allowance:min(gx,gy,gz,gi)+1e-10>=p.allowance};
  }

  function basis(p) {
    const {mx,yaw}=D.moments[p.shell];
    const g=p.kind==='arc'?rad*p.arc:0;
    const u=p.kind==='arc'?g*p.radius:p.length;
    const k=D.mass*p.height_cg*u;
    let dx=0, dz=0;
    for(const [x,z,w] of D.drag) {
      const v=x*u-z*g, r=v*abs(v)*w*p.cd;
      dx+=r*x;dz+=r*z;
    }
    return [[mx*u,0,0,0,-k,-yaw*g],[dx,-mx*u*g,0,-k*g,0,dz]];
  }

  function rows(p) {
    const a=atan2(D.axis[1],D.axis[0]), b=atan2(D.normal[1],D.normal[0]);
    const q=a+atan2(sin(b-a),cos(b-a))*p.fraction;
    const [x,y]=D.arm; const dx=cos(q),dy=sin(q),arm=x*dy-y*dx;
    const c=4*cos(p.tilt*rad),s=4*sin(p.tilt*rad);
    const indices = D.signs.map(([i,j])=>[i,j,i*j]);
    const f=[];
    for (let k=0;k<4;k++) for(let l=k+1;l<4;l++){
      const [i,j,z]=indices[k].map((v,n)=>v-indices[l][n]);
      for(const sign of [-1,1]) {
        f.push([i/(c*dx),j/(c*dy),sign*z/s,sign*i/(s*y),-sign*j/(s*x),z/(c*arm)]);
      }
    }
    return f;
  }

  function extremum(a,b) {
    a=abs(a);b=abs(b);
    if(!b)return a;
    let l=.5,h=1;
    for(let i=0;i<48;i++){
      const x=(l+h)*.5;
      if(2*a*x*x*x*(3-2*x)*(1-x)+b*(1-2*x)>0)l=x;else h=x;
    }
    const t=.5*(l+h);
    return a*(t*t*(3-2*t))**2+6*b*t*(1-t);
  }

  function solve(p) {
    const geo=space(p);
    const direction=p.kind==='arc',distance=direction?p.radius*rad*abs(p.arc):p.length;
    const [a,b]=basis(p),r=p.ramp,u=1/(1-r),t=p.duration;
    const limits=rows(p).map(f=>{
      const A=dot(f,b)*u*u,B=dot(f,a)*u/r,Z=abs(f[2])*p.hold;
      return [A,B,Z,extremum(A,B)];
    });
    let peak=0,hover=0,time=0;
    for (const [,,z,v] of limits){
      hover=max(hover,z);peak=max(peak,v/(t*t)+z);
      if(z>p.capacity||(z===p.capacity&&v>1e-14))time=Infinity;
      else if(v>1e-14)time=max(time,sqrt(v/(p.capacity-z)));
    }
    function pose(q) {
      const phi=(p.orientation+(direction?(q-.5)*p.arc:0))*rad;
      const [x,y]=rotate([direction?0:(q-.5)*p.length,p.radius],phi);
      const X=x+geo.offset_x_m,Y=y+geo.offset_y_m;
      return {x:X,y:Y,phi,shape:D.shape.map(v=>{
        const [dx,dy]=rotate(v,phi);
        return [dx+X,dy+Y];
      })};
    }
    function at(tau) {
      const q=min(1,max(0,tau)),d=min(q,1-q),x=min(1,d/r);
      const v=x*x*(3-2*x),f=6*x*(1-x)*Math.sign(.5-q);
      const s=(r*x*x*x*(1-.5*x)+max(0,d-r))*u;
      const progress=q<=.5?s:1-s;
      const h=limits.map(([A,B,Z])=>[abs(A*v*v+B*f)/(t*t),Z]);
      const load=max(...h.map(k=>k[0]+k[1]));
      const axial=max(...h.map(k=>k[0]));
      return {...pose(progress),time:q*t,progress,travel:distance*progress,
        speed:distance*u*v/t,effort:1000*load,flat:1000*axial};
    }
    return {p,pose,at,stats:{...geo,peak_mN:peak*1000,hover_mN:hover*1000,
      min_duration_s:Number.isFinite(time)?time:null,distance_m:distance,speed_ms:distance*u/t}};
  }
  return {D,rotate,solve};
})(/*DATA*/);
