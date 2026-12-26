(()=>{
'use strict';
const by=id=>document.getElementById(id);
const {abs,min,max,ceil,round,floor,pow,log10}=Math;
const text=(id,s)=>{by(id).textContent=s};
const fmt=(x,n=1)=>x==null?'—':Number(x).toLocaleString('ru-RU',{useGrouping:false,maximumFractionDigits:n,minimumFractionDigits:n});
const meter=x=>fmt(x,2)+' м';
const floor2=x=>Math.ceil(x*100-1e-8)/100;
const peak=x=>fmt(Math.ceil(x-1e-8),0)+' мН';
const colour=(id,ok)=>{by(id).className=ok?'pass':'fail'};
const init=M1.D.base;
const presets=[
 ['Сдвиг на 60 см',{kind:'shift',duration:4}],
 ['Четверть круга',{}],
 ['Быстрый круг',{arc:360,duration:12}],
 ['Плавный круг',{arc:360,duration:30}],
 ['Узкая комната',{depth:2.6,centered:false,duration:10}],
 ['Короткая дуга',{arc:30,duration:6}]
];
let p={...init};
const definitions=[
 ['route-fields',[
   ['arc','Угол дуги',15,360,5,'°',0],
   ['length','Сдвиг',10,160,5,'см',0,100],
   ['radius','Радиус',.8,2,.05,'м',2],
   ['duration','Время',1,90,.5,'с',1],
   ['capacity','Лимит на сектор',10,1000,5,'мН',0,1000],
   ['hold','Запас по высоте',0,50,1,'мН',0,1000],
 ]],
 ['room-fields',[
   ['width','Ширина',2,7,.1,'м',1],
   ['depth','Глубина',2,7,.1,'м',1],
   ['height','Потолок',2,4,.05,'м',2],
   ['level','Высота центра',.55,3,.05,'м',2],
   ['orientation','Поворот плана',-180,180,5,'°',0],
   ['allowance','Желаемый отступ',0,50,5,'см',0,100],
 ]],
 ['air-fields',[
   ['ramp','Разгон и торможение',10,50,1,'% × 2',0,100],
   ['cd','Коэффициент Cᴅ',.3,1.3,.05,'',2],
   ['height_cg','Центр масс ниже центра подъёма',0,100,5,'мм',0,1000],
   ['tilt','Наклон тяги',8,60,1,'°',0],
   ['fraction','Отклонение к нормали',0,100,5,'%',0,100],
 ]]
];
const fields=[];
let current,cache;
for(const [host,items] of definitions){
 for(const [id,title,lo,hi,step,unit,digits,factor=1] of items) {
  const block=document.createElement('div');
  block.className='entry';
  block.innerHTML='<div class="label"><label for="'+id+'">'+title+'</label><span id="'+id+'-val"></span></div>'+
     '<input type="range" min="'+lo+'" max="'+hi+'" step="'+step+'" id="'+id+'">';
  by(host).appendChild(block);
  const el=by(id);
  fields.push({id,title,unit,digits,factor,block,el});
  el.addEventListener('input',()=>{p[id]=el.valueAsNumber/factor;refresh()});
 }
}
function choose(next){
 p={...init,...next};by('cursor').value=250;refresh();
}
presets.forEach(([label,params])=>{
 const b=document.createElement('button');b.textContent=label;b.type='button';
 b.addEventListener('click',()=>choose(params));
 by('samples').appendChild(b);
});
function sync(){
 const isArc=p.kind==='arc';
 for(const {id,el,block,unit,digits,factor} of fields){
  block.hidden=id==='arc'?!isArc:id==='length'?isArc:false;
  if(id==='radius')block.querySelector('label').textContent=isArc?'Радиус':'До оси пути';
  if(abs(el.valueAsNumber-p[id]*factor)>1e-8)el.value=p[id]*factor;
  const desc=fmt(p[id]*factor,digits)+(unit==='°'?'':' ')+unit;
  text(id+'-val',desc);el.setAttribute('aria-valuetext',desc);
 }
 by('centered').checked=p.centered;by('shell').value=p.shell;
 [...by('modes').children].forEach(b=>b.setAttribute('aria-pressed',String(b.value===p.kind)));
 [...by('samples').children].forEach((b,i)=>{
   const q={...init,...presets[i][1]};
   b.setAttribute('aria-pressed',String(Object.keys(q).every(k=>p[k]===q[k])));
 });
}
for(const b of by('modes').children)b.addEventListener('click',()=>{p.kind=b.value;refresh()});
by('reset').addEventListener('click',()=>choose({}));
by('centered').addEventListener('change',e=>{p.centered=e.target.checked;refresh()});
by('shell').addEventListener('change',e=>{p.shell=e.target.value;refresh()});
function stats(s) {
 const enough=s.peak_mN<=p.capacity*1000+1e-8;
 text('effort',peak(s.peak_mN));colour('effort',enough);
 text('e-note',(enough?'Запас ':'Дефицит ')+fmt(abs(s.peak_mN-p.capacity*1000),1)+' мН');
 text('quick',s.min_duration_s==null?'—':fmt(Math.ceil(s.min_duration_s*10-1e-9)/10,1)+' с');
 text('q-note','При '+fmt(p.capacity*1000,0)+' мН на сектор');
 text('area',fmt(floor2(s.width_m),2)+' × '+fmt(floor2(s.depth_m),2)+' м');
 const fits=min(s.gap_x_m,s.gap_y_m)+1e-10>=p.allowance;
 colour('area',fits);
 text('a-note',fits?'Помещается в плане':'По плану тесно');
 text('size',fmt(p.width,1)+' × '+fmt(p.depth,1)+' м');
 for(const [id,v] of [['gx',s.gap_x_m],['gy',s.gap_y_m],['gz',s.gap_z_m],['gi',s.reference_gap_m]]){
  text(id,fmt(v*100,1)+' см');colour(id,v+1e-10>=p.allowance);
 }
 const tight=min(s.gap_x_m,s.gap_y_m,s.gap_z_m,s.reference_gap_m);
 text('gap-note',s.meets_allowance?'Отступ '+fmt(100*p.allowance,0)+' см выдержан.':
   (tight<0?'Пересечение на '+fmt(-tight*100,1)+' см.':'Для отступа не хватает '+fmt((p.allowance-tight)*100,1)+' см.'));
 const shift=(v,u,d)=>abs(v)<.005?'':fmt(abs(v),2)+' м '+(v>0?u:d);
 text('offset',p.centered?'Обе оси проходят через центр.':
  ('Сдвиг ориентира '+([shift(s.offset_x_m,'вправо','влево'),shift(s.offset_y_m,'вверх','вниз')].filter(Boolean).join(', ')||'не нужен')+'.'));
 let advice=s.min_duration_s==null?
   'Выбранного лимита недостаточно для движения с таким запасом по высоте. Для коррекции на месте нужно от '+peak(s.hover_mN)+' на сектор.':
   'При длине пути '+meter(s.distance_m)+' наибольшая скорость составит '+fmt(s.speed_ms,2)+' м/с. '+
   (enough?'Для выбранного времени расчётной тяги хватает.':'Увеличь время хотя бы до '+fmt(ceil(10*s.min_duration_s-1e-8)/10,1)+' с или измени траекторию.');
 if(!s.meets_allowance)advice+=' Изменение скорости не увеличивает геометрические зазоры.';
 text('guidance',advice+' Это модель без реверса. Шум и силы реального аппарата пока не измерены.');
}
const tr=x=>round(x*100)/100;
const path=points=>'M'+points.map(([x,y])=>tr(x)+','+tr(y)).join(' ');
const line=(x,y,X,Y,stroke,more='')=>'<line x1="'+tr(x)+'" y1="'+tr(y)+'" x2="'+tr(X)+'" y2="'+tr(Y)+'" stroke="'+stroke+'" '+more+'/>';
const label=(x,y,s,anchor='middle')=>'<text x="'+tr(x)+'" y="'+tr(y)+'" text-anchor="'+anchor+'" fill="#526671">'+s+'</text>';
const circle=(x,y,r,style)=>'<circle cx="'+tr(x)+'" cy="'+tr(y)+'" r="'+tr(r)+'" '+style+'/>';
const polygon=(q,style)=>'<path d="'+path(q)+'Z" '+style+'/>';
const seq=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(i/n));
function map(s){
 const root=by('map'),w=root.clientWidth,h=root.clientHeight;
 const extentX=max(p.width/2,p.width/2-s.gap_x_m)+.06;
 const extentY=max(p.depth/2,p.depth/2-s.gap_y_m)+.06;
 const scale=min((w-26)/(2*extentX),(h-38)/(2*extentY));
 const x=u=>w*.5+scale*u,y=v=>(h-12)*.5-scale*v,z=q=>[x(q[0]),y(q[1])];
 const x0=x(-p.width*.5),x1=x(p.width*.5),y0=y(p.depth*.5),y1=y(-p.depth*.5);
 root.setAttribute('viewBox','0 0 '+w+' '+h);
 let markup='<rect x="'+x0+'" y="'+y0+'" width="'+(x1-x0)+'" height="'+(y1-y0)+'" fill="white"/>';
 for(let a=-floor(p.width);a<=floor(p.width);a++)markup+=line(x(a/2),y0,x(a/2),y1,'#e4ede9');
 for(let a=-floor(p.depth);a<=floor(p.depth);a++)markup+=line(x0,y(a/2),x1,y(a/2),'#e4ede9');
 const sweep=seq(p.kind==='arc'?max(15,ceil(abs(p.arc)/1.5)):14,current.pose);
 const fill=s.meets_allowance?'#a7d7ca':'#f5c69c';
 markup+='<path d="'+sweep.map(v=>path(v.shape.map(z))+'Z').join(' ')+'" fill="'+fill+'" opacity=".60"/>';
 const pad=scale*p.allowance;
 markup+=polygon([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'fill="none" stroke="#718890" stroke-width="1.7"');
 if(pad)markup+=polygon([[x0+pad,y0+pad],[x1-pad,y0+pad],[x1-pad,y1-pad],[x0+pad,y1-pad]],'fill="none" stroke="#94a7a5" stroke-dasharray="3 5"');
 const ox=x(s.offset_x_m),oy=y(s.offset_y_m);
 markup+=circle(ox,oy,p.reference*scale,'fill="#dce3e9" stroke="#526571" stroke-dasharray="4 3"');
 markup+=circle(ox,oy,2.4,'fill="#536c78"');
 const trace=sweep.map(t=>z([t.x,t.y]));
 markup+='<path d="'+path(trace)+'" fill="none" stroke="#047969" stroke-dasharray="5 4" stroke-width="1.85"/>';
 markup+=circle(...trace[0],3.7,'fill="white" stroke="#047969" stroke-width="1.7"');
 markup+=circle(...trace[trace.length-1],3.4,'fill="#047969"');
 const ruler=scale>=72?.5:1,xr=w-15-scale*ruler;
 markup+=line(xr,h-12,w-15,h-12,'#617782','stroke-width="1.6"')+line(xr,h-15,xr,h-9,'#617782')+
   line(w-15,h-15,w-15,h-9,'#617782')+label(xr-7,h-8,(ruler===1?'1':'0,5')+' м','end');
 markup+='<g id="craft"></g>';
 root.innerHTML=markup;
 by('legend').querySelector('.env').style.background=fill;
 return spot=>{
  const X=x(spot.x),Y=y(spot.y),body=spot.shape.map(z);
  const ray=k=>{const [a,b]=M1.rotate([0,-k],spot.phi);return [X+scale*a,Y-scale*b]};
  const tip=ray(.51);
  const eye=ray(.35);
  const compass=([a,b])=>{const [c,d]=M1.rotate([a,b],spot.phi);return [X+scale*c,Y-scale*d]};
  const palette={crown:'#506e82',back:'#597888',top:'#3b596c',wing:'#274456',side:'#183444'};
  const panels=M1.D.panels.map(([key,face])=>polygon(face.map(compass),'fill="'+palette[key]+'" stroke="#b1cdc9" stroke-opacity=".48" stroke-width=".58"')).join('');
  by('craft').innerHTML=line(...tip,ox,oy,'#506c7a',p.kind==='arc'?'stroke-dasharray="3 5" opacity=".8"':'opacity="0"')+
    polygon(body,'fill="#edf5f2" stroke="#547784" stroke-width="1.0" stroke-dasharray="2 3"')+panels+
    polygon([compass([-.09,-.33]),tip,compass([.09,-.33])],'fill="#124358"')+
    line(X,Y,...ray(.5),'#d0eee6','stroke-width="1.8"')+
    circle(...eye,max(2.5,scale*.066),'fill="#8ce5ce" stroke="#ecfffa" stroke-width="1.4"')+
    circle(X,Y,2,'fill="#f3fffb"');
 };
}

function plot(s){
 const root=by('plot'),w=root.clientWidth,h=root.clientHeight;
 const L=51,T=15,R=w-17,B=h-24;
 const want=max(s.peak_mN,p.capacity*1000)/4;
 const base=pow(10,floor(log10(want)));
 const dy=[1,1.5,2,2.5,3,4,5,6,8,10].find(d=>d*base>=want)*base;
 const top=dy*4;
 const x=q=>L+(R-L)*q,y=n=>B-(B-T)*n/top;
 root.setAttribute('viewBox','0 0 '+w+' '+h);
 let markup='';
 for(let i=0;i<5;i++){
  const y0=y(i*dy);
  markup+=line(L,y0,R,y0,'#e1e9e9')+label(L-9,y0+4,fmt(i*dy,Number.isInteger(i*dy)?0:1),'end');
 }
 const ticks=w>390?6:4;
 for(let i=0;i<=ticks;i++){
   const t=p.duration*i/ticks;
   markup+=label(x(i/ticks),B+19,fmt(t,abs(t-round(t))>.0001?1:0)+(i===ticks?' с':''),i===ticks?'end':i===0?'start':'middle');
 }
 const trace=seq(400,q=>current.at(q));
 const pts=key=>trace.map((d,i)=>[x(i/400),y(d[key])]);
 const curve=path(pts('effort'));
 const ycap=y(p.capacity*1000);
 markup+='<path d="'+curve+' L'+R+','+B+' '+L+','+B+'Z" fill="#e1f3eb" opacity=".8"/>';
 markup+='<path d="'+path(pts('flat'))+'" stroke-width="1.7" stroke="#466398" fill="none" stroke-dasharray="4 4"/>';
 markup+='<path d="'+curve+'" stroke="#007569" stroke-width="2.4" fill="none"/>';
 markup+=line(L,ycap,R,ycap,'#aa541e','stroke-width="1.55" stroke-dasharray="7 5"')+'<g id="pick"></g>';
 root.innerHTML=markup;
 return {select:u=>max(0,min(1,(u-L)/(R-L))),mark:(q,spot)=>{
    by('pick').innerHTML=line(x(q),T,x(q),B,'#355664','stroke-width="1.1"')+
       circle(x(q),y(spot.effort),4.4,'fill="'+(spot.effort<=p.capacity*1000?'#006a60':'#a94324')+'" stroke="white" stroke-width="1.6"');
 }};
}
function sample(){
 if(!cache)return;
 const q=by('cursor').valueAsNumber/1000,d=current.at(q);
 cache.place(d);cache.mark(q,d);
 text('when',fmt(d.time,2)+' с');
 text('sample',fmt(d.speed,2)+' м/с · '+fmt(d.effort,0)+' мН');
 by('cursor').setAttribute('aria-valuetext',by('when').textContent+' · '+by('sample').textContent);
}
function refresh(){
 sync();
 current=M1.solve(p); const s=current.stats;
 stats(s);
 cache={...plot(s),place:map(s)};sample();
}
by('cursor').addEventListener('input',sample);
const chart=by('plot');
function seek(e){
 const left=chart.getBoundingClientRect().left;
 by('cursor').value=round(1000*cache.select(e.clientX-left));sample();
}
chart.addEventListener('pointerdown',e=>{chart.setPointerCapture(e.pointerId);seek(e)});
chart.addEventListener('pointermove',e=>{if(chart.hasPointerCapture(e.pointerId))seek(e)});
by('export').addEventListener('click',()=>{
 const name=p.kind==='arc'?'arc':'shift';
 const data=seq(400,q=>current.at(q)),head=['time_s','x_m','y_m','cw_rad','progress','distance_now_m','speed_now_ms','peak_now_mN','zero_z_mN'];
 const all={...p,...current.stats};
 const val=n=>typeof n==='number'?Number(n.toPrecision(10)):n;
 const rows=[[...head,...Object.keys(all)],...data.map(d=>[d.time,d.x,d.y,d.phi,d.progress,d.travel,d.speed,d.effort,d.flat,...Object.values(all)].map(val))];
 const href=URL.createObjectURL(new Blob(['\ufeff'+rows.map(a=>a.join(',')).join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=href;a.download='AIR-A-M1-'+name+'.csv';
 document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(href),3000);
});
let raf=0;
const observe=new ResizeObserver(()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(refresh)});
observe.observe(by('map'));observe.observe(chart);
refresh();
})();
