"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const num=(v,d=0)=>v.toLocaleString("ru-RU",{maximumFractionDigits:d,minimumFractionDigits:d}).replace("-","−");
  const signed=(n,d=0)=>Math.abs(n)<.5*10**(-d)?num(0,d):(n>0?"+":"")+num(n,d);
  const range=(val,min,max)=>Math.max(min,Math.min(max,val));
  const initial={...labData.defaultPlant,force:.030,stress:false};
  const samples=[
    ["Баланс +100 мг",{}],
    ["Точный баланс",{excess_g:0}],
    ["Тепло электроники",{excess_g:0,heat_w:.50}],
    ["Сквозняк",{excess_g:0,draft:.08}],
    ["Сбои и толчки",{excess_g:-.10,heat_w:.50,gradient:.5,draft:.03,bias:-.006,sensor_sd:.009,delay_samples:3,thrust_tau:.35,scale:.88,stress:true}],
    ["Слабая тяга",{excess_g:.50,heat_w:.5,force:.005}],
  ];
  // SI field, label, unit, display factor, min, max, step, decimals, signed?
  const sliders=[
    ["excess_g","Запас подъёма","мг",1000,-1500,1500,1,0,true],
    ["force","Суммарная тяга","мН",1000,5,60,1,0,false],
    ["heat_w","Тепло в газ","Вт",1,0,1.5,.05,2,false],
    ["draft","Поток по высоте","см/с",100,-15,15,.5,1,true],
    ["delay_samples","Задержка","мс",100,0,600,100,0,false],
    ["thrust_tau","Отклик привода τ","мс",1000,100,650,10,0,false],
    ["scale","Доля тяги","%",100,60,130,1,0,false],
    ["sensor_sd","Шум дальномера σ","мм",1000,0,20,1,0,false],
    ["bias","Смещение показаний","мм",1000,-20,20,1,0,true],
    ["gradient","Градиент воздуха","°C/м",1,-.5,1.5,.1,1,true],
    ["heat_tau","Теплообмен τ","с",1,30,240,5,0,false],
    ["loss_g_day","Потеря подъёма","г/сут",1,0,2,.05,2,false],
  ];
  let state={...initial},run,free,preset=0,span=300,probe=30;
  const buffers=[];
  const header=["time_s","z_m","speed_m_s","gas_offset_K","thrust_N","command_N","range_m","load_N","free_z_m","free_speed_m_s","free_gas_offset_K"];
  const palette={ink:"#4f6570",grid:"#e0e8e6",mint:"#ebf7f3",green:"#007668",blue:"#385e99",amber:"#b35b17",mid:"#9cb2ae",alert:"#ad3738"};
  const svg=(tag,attr,body="")=>"<"+tag+" "+attr+">"+body+"</"+tag+">";
  const ln=(x,y,X,Y,stroke,width=1,extra="")=>svg("line",'x1="'+x+'" x2="'+X+'" y1="'+y+'" y2="'+Y+'" stroke="'+stroke+'" stroke-width="'+width+'" '+extra);
  const txt=(x,y,t,anchor="end",f=palette.ink)=>svg("text",'x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="12" fill="'+f+'"',t);

  function makeSlider(spec,idx){
    const [key,title,unit,scale,lo,hi,step,d,showSign]=spec;
    const block=document.createElement("div");
    block.innerHTML='<div class="field"><label for="v_'+key+'">'+title+'</label><output for="v_'+key+'" id="o_'+key+'"></output></div><input type="range" id="v_'+key+'" min="'+lo+'" max="'+hi+'" step="'+step+'">';
    $(idx<4?"primary":"extra").append(block);
    const el=$("v_"+key);
    const refresh=()=>{
      const v=state[key]*scale;
      el.value=v;
      el.style.setProperty("--f",((v-lo)/(hi-lo)*100)+"%");
      const copy=(showSign?signed(v,d):num(v,d))+" "+unit;
      $("o_"+key).textContent=copy;
      el.setAttribute("aria-valuetext",copy);
    };
    buffers.push(refresh);
    el.addEventListener("input",()=>{
      state[key]=+el.value/scale;
      refresh();custom();
    });
  }
  function choose(index){
    preset=index;
    state={...initial,...samples[index][1]};
    buffers.forEach(f=>f());
    $("shape").value=state.mz;
    $("stress").checked=state.stress;
    recalc();
  }
  function custom(){preset=-1;queue();}
  let frame;
  function queue(){
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(recalc);
  }
  function metric(id,v,unit=""){
    $(id).innerHTML=v+(unit?' <small>'+unit+'</small>':'');
  }
  function recalc(){
    document.querySelectorAll("#samples button").forEach((b,i)=>b.setAttribute("aria-pressed",String(i===preset)));
    run=AirHeight.simulate(state,state.force,state.stress);
    free=AirHeight.simulate(state,state.force,state.stress,false);
    const bad=run.peak>.1;
    $("peak").classList.toggle("warn",bad);
    metric("peak",num(run.peak*100,1),"см");
    metric("free",free.cross===null?"&gt; 300":num(free.cross,1),"с");
    metric("starts",num(run.starts));
    metric("gaps",run.median?num(run.median,1):"0","с");
    $("usage").textContent="Команда включена "+num(run.duty,1)+"% времени";
    let head=bad?"Выход за ±10 см на "+num(run.cross,1)+" с.":"Пять минут в пределах ±10 см.";
    if(run.cutoff) head+=" Расчёт остановлен на "+num(run.duration,1)+" с при отклонении более 40 см.";
    const rest=" Суммарная пауза¹ — "+num(run.duration*run.low/100,1)+" с ("+num(run.low,1)+"%).";
    $("verdict").textContent=head+rest;
    $("verdict").classList.toggle("warn",bad);
    draw();
  }

  let panels=[];
  function graph(id,power,axis) {
    const el=$(id), W=Math.max(120,el.clientWidth), H=el.clientHeight;
    const left=37,right=16,bot=26,top=11;
    const w=W-left-right,h=H-top-bot, pX=t=>left+w*t/span, pY=z=>top+h*.5*(1-z/axis);
    const step=span===300?(W>=500?30:60):span===120?(W>=500?15:30):(W>=500?5:10);
    const clip=id+"_clip";
    let g='<defs><clipPath id="'+clip+'"><rect x="'+left+'" y="'+top+'" width="'+w+'" height="'+h+'"/></clipPath></defs>';
    if(!power) g+=svg("rect",'x="'+left+'" y="'+pY(10)+'" width="'+w+'" height="'+(pY(-10)-pY(10))+'" fill="'+palette.mint+'"');
    if(run.cutoff&&run.duration<span){
      g+=svg("rect",'x="'+pX(run.duration)+'" y="'+top+'" width="'+(pX(span)-pX(run.duration))+'" height="'+h+'" fill="#faf3f0"');
      g+=ln(pX(run.duration),top,pX(run.duration),pY(-axis),palette.alert,1,'stroke-dasharray="3 3"');
      if (pX(span)-pX(run.duration)>145) g+=txt(pX(span)-8,top+14,"расчёт завершён","end",palette.alert);
    }
    for(let t=0;t<=span;t+=step){
      g+=ln(pX(t),top,pX(t),pY(-axis),palette.grid);
      g+=txt(pX(t),H-6,t===span?t+" с":String(t),"middle");
    }
    let ticks=power?[-axis,0,axis]:axis<=15?[-10,-5,0,5,10]:axis<=25?[-20,-10,0,10,20]:[-40,-20,-10,0,10,20,40];
    for(const tick of ticks){
      g+=ln(left,pY(tick),pX(span),pY(tick),tick===0?palette.mid:!power&&Math.abs(tick)===10?"#a5cfc4":palette.grid,1);
      g+=txt(left-8,pY(tick)+4,signed(tick));
    }
    function path(source,col,scale,stroke,width,dash){
      let points="";
      for(const r of source.rows){
        if(r[0]>span+.00001)break;
        points+=(points?"L":"M")+pX(r[0]).toFixed(2)+" "+pY(r[col]*scale).toFixed(2);
      }
      return svg("path",'d="'+points+'" fill="none" stroke="'+stroke+'" stroke-width="'+width+'" stroke-linejoin="round" stroke-linecap="round" '+dash);
    }
    let curves=path(run,power?4:1,power?1000:100,power?palette.blue:palette.green,2.1,"");
    if(!power && $("ghost").checked) curves+=path(free,1,100,palette.amber,1.8,'stroke-dasharray="5 5"');
    g+=svg("g",'clip-path="url(#'+clip+')"',curves);
    g+=svg("g",'id="point_'+id+'"');
    el.setAttribute("viewBox","0 0 "+W+" "+H);
    el.innerHTML=g;
    return {id,pX,pY,left,w,power,axis};
  }
  function draw(){
    if(!run)return;
    const y=run.peak*100, amp=state.force*1000*Math.max(1,state.scale*(state.stress?1.08:1));
    panels=[graph("position",false,y<13?13:y<=22?23:45),graph("effort",true,Math.ceil(amp/5)*5)];
    showProbe();
  }
  function showProbe(){
    const index=range(Math.round(probe*10),0,Math.min(span*10,run.rows.length-1));
    const [t,z,,d,f]=run.rows[index];
    for(const {id,pX,pY,power,axis} of panels){
      const cx=pX(t), cy=pY(power?f*1000:z*100),fill=power?palette.blue:palette.green;
      $("point_"+id).innerHTML=ln(cx,pY(axis),cx,pY(-axis),"#6b858d",1,'stroke-dasharray="3 3"')+
        svg("circle",'cx="'+cx+'" cy="'+cy+'" r="4" fill="'+fill+'" stroke="#fff" stroke-width="1.6"');
    }
    $("pt").textContent=num(t,1)+" с";
    $("pz").textContent=signed(z*100,1)+" см";
    $("pf").textContent=signed(f*1000,1)+" мН";
    $("pk").textContent=signed(d,3)+" °C";
  }
  function probeAt(e) {
    if(!panels.length)return;
    const x=e.clientX-$("position").getBoundingClientRect().left;
    probe=range((x-panels[0].left)*span/panels[0].w,0,Math.min(span,run.duration));
    showProbe();
  }
  function save(){
    const entries=Object.entries(state);
    const lines=[header.concat(entries.map(a=>a[0])).join(",")];
    const values=entries.map(a=>a[1]);
    for(let i=0;i<Math.max(run.rows.length,free.rows.length);i++){
      const row=run.rows[i]||[free.rows[i][0],null,null,null,null,null,null,null];
      const other=free.rows[i]?free.rows[i].slice(1,4):[null,null,null];
      lines.push([...row,...other,...values].map(n=>typeof n==="number"?Number(n.toPrecision(11)):n).join(","));
    }
    const a=document.createElement("a");
    a.download="AIR-A-H1.csv";
    a.href=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
    document.body.append(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  sliders.forEach(makeSlider);
  samples.forEach(([label],i)=>{
    const b=document.createElement("button");
    b.type="button"; b.textContent=label; b.addEventListener("click",()=>choose(i));
    $("samples").append(b);
  });
  $("shape").addEventListener("change",()=>{state.mz=+$("shape").value;custom();});
  $("stress").addEventListener("change",()=>{state.stress=$("stress").checked;custom();});
  $("reset").addEventListener("click",()=>choose(0));
  $("ghost").addEventListener("change",draw);
  $("export").addEventListener("click",save);
  $("plots").addEventListener("pointermove",e=>{if(e.pointerType==="mouse")probeAt(e);});
  $("plots").addEventListener("pointerdown",probeAt);
  $("plots").addEventListener("keydown",e=>{
    if(!["ArrowRight","ArrowLeft","Home","End"].includes(e.key))return;
    e.preventDefault();
    if(e.key==="Home")probe=0;
    else if(e.key==="End")probe=Math.min(span,run.duration);
    else probe=range(probe+(e.key==="ArrowRight"?1:-1)*(e.shiftKey?.1:1),0,Math.min(span,run.duration));
    showProbe();
  });
  document.querySelectorAll("#range button").forEach(b=>b.addEventListener("click",()=>{
    span=+b.dataset.sec;
    probe=Math.min(probe,span);
    document.querySelectorAll("#range button").forEach(s=>s.setAttribute("aria-pressed",String(s===b)));
    draw();
  }));
  choose(0);
  new ResizeObserver(()=>draw()).observe($("plots"));
})();
