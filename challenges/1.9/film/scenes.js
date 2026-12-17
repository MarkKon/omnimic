// ---------------------------------------------------------------- shared by the 3.8 example
const CB=['focus','plus','minus'],FOC=['focus 0','+30 nm','−30 nm'];
const R1=D.first.reading,fx=(i,n)=>minus(R1[i].toFixed(n)),ROWS=[['defocus',0,-1,1,'nm'],['twofold astigmatism',1,2,1,'nm'],['coma',3,4,0,'nm'],['threefold astigmatism',5,6,0,'nm'],['spherical aberration',7,-1,1,'µm'],['fourfold astigmatism',8,9,2,'µm']];
// Reuse the same path and highlights, running the sweep in 1.25 seconds.
function signalB(C,t,a,route,given){return signal(C,(t-a)*1.88,0,route,given)}
function table(head,n,join=0){
 al(head,()=>{T('x',out+362,667,26,G,end);T('y',out+462,667,26,G,end);ROWS.forEach((r,i)=>{const y=719+i*48;line([[out,y-35],[1865,y-35]],L,1.5);T(r[0],out,y,27);T(r[4],1865,y,26,G,end)})});
 ROWS.forEach(([,i,j,d],r)=>{
  const value=(index,x,col)=>al(min(1,n-index)*(1-e(join,.45,.82)),()=>T(fx(index,d),out+x-700*join+(1700-out-x)*join**3,mix(719+r*48,716,join**3),29,col,end));
  value(i,j<0?424:362,r===2?A:W);if(j>0)value(j,462,W)})}
function carbon(i){const x=138.5+163*i;round(CB[i],x,360,157);T(FOC[i],x,478,26,W,mid)}
Object.assign(one.carbon,{title:TASK.carbon,image:'Images: carbon film, simulated',draw:()=>{for(let j=0;j<3;j++)carbon(j)}});

// ---------------------------------------------------------------- 9a task 1.9: ask for focus and astigmatism, then for the crystal
// Task 1.9 has two parts, so the model runs twice: first the TEM image, then the diffraction pattern.
function pair(a,b){[['tem','TEM image',60,a],['diff','Diffraction',238,b]].forEach(([n,w,x,k])=>al(mix(.28,1,k),()=>{pic(n,x,279,162);T(w,x+81,476,26,W,mid)}))}
function row(a,y,n,v,hot){al(a,()=>{line([[out,y-37],[1865,y-37]],L,1.5);T(n,out,y,hot?32:28,hot?A:W);T(v,1865,y,hot?32:30,hot?A:W,end)})}
function opticsAnswer(u,v){const [f,a,g]=D.gallery.ctf,d=D.diff,p=v=>v>.999?'> 99.9 %':v<.001?'< 0.1 %':(100*v).toFixed(1)+' %';
 [['defocus',minus(f.toFixed(1))+' nm'],['astigmatism',a.toFixed(1)+' nm'],['astigmatism direction',g.toFixed(0)+'°']].forEach(([n,w],i)=>row(u-i,690+i*50,n,w));
 row(v,904,'strontium titanate',p(d.prob.sto),1);al(v,()=>T(`gold ${p(d.prob.au)}, silicon ${p(d.prob.si)}`,out,942,25,G));row(v-1,998,'lattice constant, from a table','3.905 Å')}
LEN['9a']=5.4;HOLD['9a']=3;
S['9a']=t=>{const q=(a,b)=>e(t,a,b),X=one.ctf,Y=one.diff,o=1-q(0,.35),i=q(.08,.72),m=q(.18,.83),f=1-m,n=q(3.2,3.55),z=q(5.02,5.35);
 base({flow:f,token:1,given:max(f,n)});name();atoms(0,o,o,o,1-i);n>0?fields(X,Y,n):fields(one.atoms,X,m);
 al(1-o,()=>T('Maps',out,182,28,tint(W,N,m)));slot(m);labels(1,mix(out+10,out,m),mix(810,634,m),mix(out+10,out,m),mix(852,850,m),max(f,n));
 lift(o,()=>title('One model.'),-14);lift(q(.26,.65),()=>title(X.title));lift(n,()=>given(`camera length ${D.diff.camera_mm} mm`));
 lift(i,()=>T(X.image,60,182));
 c.save();if(i<1){c.beginPath();c.rect(60,145,483,400);c.clip();c.translate(-483*i,0);atoms(1,0,0,0,0);c.translate(483,0)}pair(max(1-n,z),n);c.restore();
 if(t<3.2){al(i,()=>tokens(X,signalB(X,t,1.2,'token')));lift(q(.41,.89),()=>ask(X))}
 else{al(1-n,()=>tokens(X));al(n,()=>tokens(Y,signalB(Y,t,3.7,'token',1)));lift(1-2*n,()=>ask(X),-12);lift(2*n-1,()=>ask(Y),12)}
 opticsAnswer((t-2.3)/.16,(t-4.85)/.16)};

// ---------------------------------------------------------------- 9b what the lens does to the image, and the score
// Three public images. The mint rings are calculated from the three numbers that the model read, see ../spectra.py.
const HEAD9=['Close to focus','Far from focus','Astigmatism, low dose'],wide9=[330,960,1590],tight9=[235,615,995],x9=[1330,1490,1650,1810],y9=v=>800-(v-94)*52;
LEN['9b']=5.6;HOLD['9b']=4;
S['9b']=t=>{const q=(a,b)=>e(t,a,b),s=q(3.1,3.8),O=D.optics;
 al(1-q(0,.4),()=>S['9a'](99));lift(q(.25,.6),()=>title('Defocus and astigmatism leave dark rings'));
 O.cases.forEach((v,i)=>{const x=mix(wide9[i],tight9[i],s),a=.35+.2*i,r=q(1.7+.35*i,2.5+.35*i);
  lift(q(a,a+.4),()=>{T(HEAD9[i],x,168,32,W,mid);pic(v.case+'i',x-115,190,230)});
  al(q(a+.45,a+.85),()=>{T('its spectrum',x,453,26,G,mid);pic(v.case+'s',x-175,472,350)});
  if(r>0){c.save();c.beginPath();c.rect(x,472,175,350);c.clip();c.beginPath();c.arc(x,647,250*r,0,2*P);c.clip();pic(v.case+'r',x-175,472,350);c.restore()}
  al(q(1.5+.35*i,1.8+.35*i),()=>{T(`defocus ${minus(v.defocus.toFixed(1))} nm`,x,866,29,A,mid);T(`astigmatism ${v.astigmatism.toFixed(1)} nm`,x,904,29,A,mid)})});
 const n=mix(960,615,s);
 al(q(2.5,2.9),()=>{T('Mint: read by the model, and the rings that follow from it',n,976,28,A,mid);T('Simulated public test images, 10 nm wide shown',n,1018,26,G,mid)});
 lift(q(3.7,4.1),()=>{T('OmniMic',1230,180,40,W,big);T(O.score.toFixed(1),1230,320,150,A,{...big,w:600});T('of 100',1250+width(O.score.toFixed(1),150,600,-.045),320,42,W,{ls:-.03})});
 lift(q(3.95,4.3),()=>T(`Our classical ring fit: ${O.fit.toFixed(1)}`,1230,392,42,W,{ls:-.03}));
 al(q(4.1,4.4),()=>{[94,96,98,100].forEach(v=>{line([[1290,y9(v)],[1865,y9(v)]],'#2b2f2f',1.5);T(v,1272,y9(v)+9,26,G,end)});['50','200','1000','no noise'].forEach((w,i)=>T(w,x9[i],842,27,W,mid));T('electron counts per pixel',1570,882,27,G,mid)});
 [[O.fitByDose,'#dfe4e3','ring fit',62],[O.byDose,A,'OmniMic',-22]].forEach(([y,col,w,dy],j)=>{const p=y.map((v,i)=>[x9[i],y9(v)]),k=q(4.3+.25*j,4.9+.25*j);if(k<=0)return;line(part(p,0,len(p)*k),col,5);p.forEach((v,i)=>{if(k>=i/3-.01)disc(...v,9,col,3)});al(k,()=>T(w,p[0][0]-20,p[0][1]+dy,28,col,{w:700}))});
 lift(q(5.05,5.4),()=>T(`Astigmatism below 3 nm: ${O.weak.toFixed(1)}`,1230,944,32,W));
 lift(q(5.2,5.55),()=>['1,000 simulated validation images, negative','defocus only. Official scoring formula.'].forEach((w,i)=>T(w,1230,985+i*36,27,G)))};

// ---------------------------------------------------------------- 6 three more problems
const B={x:16,y:656,d:320},Z={x:192,y:896,d:72};
const crop=(x,y,d,b,n='wse')=>c.drawImage(I[n],b.x,b.y,b.d,b.d,x,y,d,d),marks=(b,x,y,d)=>D.defects.filter(([u,v])=>u>b.x&&u<b.x+b.d&&v>b.y&&v<b.y+b.d).map(([u,v])=>[x+(u+.5-b.x)*d/b.d,y+(v+.5-b.y)*d/b.d]);
function exchange(O,C,i,w,lit){
 // Replace the images within one aperture, wide enough for three Ronchigrams. Keep the ports and shared words at rest.
 c.save();c.beginPath();c.rect(60,yMap,483,345);c.clip();c.translate(-483*i,0);if(i<1)O.draw();c.translate(483,0);if(i>0)C.draw();c.restore();
 lift(1-2*i,()=>T(O.image,60,182),-9);lift(2*i-1,()=>T(C.image,60,182),9);
 al(1-i,()=>tokens(O));al(i,()=>tokens(C,lit));
 lift(1-2*w,()=>ask(O),-12);lift(2*w-1,()=>ask(C),12)}
function defectAnswer(a,r,zoom){al(a,()=>{const s=MAP/B.d,p=marks(B,out,yMap,MAP);T('Map: likely defects',out,182,28,A);crop(out,yMap,MAP,B);
 inside(out,yMap,MAP,()=>rings(p.map(([x,y])=>[x,y,ease(r*1.6-.6*(x-out)/MAP)]),11));al(e(zoom,.8,1),()=>T(`${p.length} places marked by the model`,out,614,26));
 if(zoom>0){const zx=out+(Z.x-B.x)*s,zy=yMap+(Z.y-B.y)*s,zd=Z.d*s,g=e(zoom,.25,.85),x=mix(zx,1525,g),y=mix(zy,675,g),d=mix(zd,335,g);al(zoom*5,()=>box(zx,zy,zd,zd,W,{r:0,k:3}));if(g>0){line([[zx+zd,zy],[x+d,y]],W,2);crop(x,y,d,Z,'wse2x');inside(x,y,d,()=>rings(marks(Z,x,y,d),mix(11,30,g)));box(x,y,d,d,W,{r:0,k:3})}}})}
LEN['6a']=4;HOLD['6a']=2;
S['6a']=t=>{const q=(a,b)=>e(t,a,b),C=one.defect,f=q(1.04,1.62),m=q(2.73,2.98);const open=q(0,.72);
 // Part the plot and its summary along their existing gutter.
 if(open<1)for(const side of [-1,1])al(1-open,()=>{
  c.translate(side*425*open,0);c.beginPath();c.rect(side<0?0:1180,0,side<0?1180:740,1080);c.clip();S['9b'](99)});

 al(q(.06,.36),()=>box(585,140,705,905,null,{fill:'#000',r:22}));
 const side=q(.36,.72);
 al(q(.12,.62),()=>{base({flow:f,token:1-f,given:0},{...ALL,desc:side,given:side,out:side});name()});
 al(side,()=>{al(1-q(2.6,2.8),()=>T('Maps',out,182,28,tint(N,W,f)));slot(1-m);labels(1-f,out+10,810,out+10,852);fields(C)});
 lift(q(.39,.74),()=>title(C.title));lift(q(.56,.97),()=>{C.draw();T(C.image,60,182)});lift(q(.83,1.21),()=>ask(C));al(q(.73,1),()=>tokens(C,signalB(C,t,1.62,'flow')));defectAnswer(m,lin(t,2.9,3.44),lin(t,3.36,3.98))};

// ---------------------------------------------------------------- 38 the alignment question as a short example
LEN['38']=3.95;HOLD['38']=2;
S['38']=t=>{const q=(a,b)=>e(t,a,b),O=one.defect,C=one.carbon,o=1-q(0,.32),i=q(.16,.76),w=q(.58,1.1),f=1-q(.96,1.54),m=1-f;
 base({flow:f,token:m,given:0},ALL,mix(404,545,i));name();lift(o,()=>title(O.title),-14);lift(q(.23,.58),()=>title(C.title));fields(O,C,i);
 defectAnswer(o,1,1);al(q(.27,.48),()=>T('Maps',out,182,28,tint(N,W,f)));slot(1-o);labels(m,mix(out+10,out,m),mix(810,667,m),mix(out+10,out,m),mix(852,1018,m));
 exchange(O,C,i,w,signalB(C,t,1.54,'token'));table(q(2.55,2.85),(t-2.85)/.102)};
LEN['6c']=3.2;HOLD['6c']=1.5;
let cellEdge=[];
function cellAnswer(a,k){al(a,()=>{T('Map: the cell',out,182,28,A);pic('cell',out,yMap,MAP)});const s=MAP/256,p=cellEdge.map(([x,y])=>[out+x*s,yMap+y*s]);if(k>0)inside(out,yMap,MAP,()=>{al(e(k,.7,1),()=>{c.beginPath();c.moveTo(out-8,p[0][1]);p.forEach(v=>c.lineTo(...v));c.lineTo(out-8,p.at(-1)[1]);c.closePath();c.fillStyle='#64ffcb33';c.fill()});const l=part(p,0,len(p)*e(k,0,.8));if(l.length>1)line(l,A,4.5)})}
S['6c']=(t,moved)=>{const q=(a,b)=>e(t,a,b),O=one.carbon,C=one.cell,o=1-q(0,.32),i=q(.16,.76),w=q(.46,.94),f=q(.84,1.42),m=1-f,a=q(2.49,2.73);
 base({flow:f,token:m,given:0},ALL,mix(545,404,i));if(!moved)name();lift(o,()=>title(O.title),-14);lift(q(.23,.58),()=>title(C.title));fields(O,C,i);al(o,()=>table(1,99));
 al(1-q(2.39,2.56),()=>T('Maps',out,182,28,tint(N,W,f)));slot(1-a);labels(m,mix(out+10,out,m),mix(810,667,m),mix(out+10,out,m),mix(852,1018,m));
 exchange(O,C,i,w,signalB(C,t,1.42,'flow'));cellAnswer(a,lin(t,2.64,3.18))};

