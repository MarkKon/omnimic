// The parts of the film that are about challenge 1.20. build.py puts them into the 3.8 film.
//# question
col:{title:TASK.col,image:'Image: In₂Se₃, simulated',fields:['STEM',...F],known:[0,1],askTitle:'Question',words:[['centre','atom_column']],tokens:[grid(8,11.5),qs(1,0)]},
//# columns
const colMap=(x,y,d)=>pic('colmap',x,y,d),colXY=(p,x,y,d)=>[x+(p[0]+.5)*d/128,y+(p[1]+.5)*d/128];
LEN['3']=3.4;HOLD['3']=4;
S['3']=(t,join=0)=>{const q=(a,b)=>e(t,a,b),C=one.col,o=1-q(0,.35),move=q(.18,.83),i=q(.08,.72),a=1-e(join,0,.45),m=q(2.12,2.42);
 al(a,()=>{
  base({flow:1,token:1-move,given:1-move});name();atoms(0,o,o,o,1-i);fields(one.atoms,C,move);
  al(1-o,()=>al(1-m,()=>T('Maps',out,182,28)));slot(move*(1-m));labels(1-move,out+10,810,out+10,852,1-move);
  lift(i,()=>T(C.image,60,182));lift(q(.41,.89),()=>ask(C));al(i,()=>tokens(C,signalB(C,t,.99,'flow')));
  lift(o,()=>title('One model.'),-14);lift(q(.26,.65),()=>title(C.title));
  if(i<1){al(o,()=>{T('Images',60,182)});c.save();c.beginPath();c.rect(60,145,483,400);c.clip();c.translate(-483*i,0);pic('crystal',60,yMap,340);c.translate(483,0);pic('col',60,yMap,340);c.restore()}
  else pic('col',60,yMap,340)});
 al(m*a,()=>T('Map: column centres',out,182,28,A));
 if(!join)al(m,()=>{colMap(out,yMap,MAP);box(out,yMap,MAP,MAP,L,{r:4})});
 al(q(2.9,3.3)*a,()=>T(`${D.col.atoms.length} atomic columns`,out,614,26))};

//# distances
// ---------------------------------------------------------------- 5 column centres -> distances
LEN['5']=6.6;HOLD['5']=9;
const signed=v=>abs(v)<.05?'0.0':(v<0?'−':'+')+abs(v).toFixed(1),errX=v=>1402+v*19.5;
function badge(s,x,y){disc(x,y,19,'#fff',5);T(s,x,y+9,25,'#000',{...mid,w:700})}
S['5']=t=>{const q=(a,b)=>e(t,a,b),k=q(.1,.98),x=mix(out,60,k),y=mix(yMap,140,k),d=mix(MAP,860,k);
 if(t<1)S['3'](99,q(.04,.98));
 lift(q(.29,.62),()=>title('From columns to distances'));
 colMap(x,y,d);al(q(.75,1.35),()=>pic('col',x,y,d));
 inside(x,y,d,()=>rings(D.col.atoms.map(p=>[...colXY(p,x,y,d),ease(lin(t,1.3,2)*1.6-.6*p[0]/128)]),14));
 al(q(1.5,1.9),()=>T('Simulated test image, middle-ranked of 400. Edge columns are not scored.',60,1044,25,G));
 // The same three distances on the image and in the rows.
 D.col.rows.forEach((r,i)=>{const a=2.1+i*.45,[u,v]=r.ends.map(p=>colXY(p,x,y,d)),Y=192+i*170,w=part([u,v],15,len([u,v])-15),g=q(a,a+.35);
  if(g>0){const l=part(w,0,len(w)*g);if(l.length>1){line(l,'#000',13);line(l,W,6)}}
  al(q(a+.2,a+.45),()=>{badge('abc'[i],(u[0]+v[0])/2,(u[1]+v[1])/2);badge('abc'[i],1001,Y-11);T(r.name,1036,Y,34,W,{ls:-.03});T(`${r.pm.toFixed(1)} pm, true ${r.true.toFixed(1)}`,1865,Y,28,G,end)});
  const s=q(3.75+i*.12,4.3+i*.12);
  al(s,()=>[['OmniMic',A],['Atomap',G]].forEach(([n,col],j)=>{const Z=Y+47+j*42,[m,h]=[r.bias[j],r.std[j]*s];T(n,1036,Z+9,28,col);
   line([[errX(m-h),Z],[errX(m+h),Z]],col,12);disc(errX(m),Z,6,'#fff',3);T(`${signed(m)} ± ${r.std[j].toFixed(1)}`,1865,Z+10,30,col,end)}))});
 al(q(3.5,3.8),()=>{line([[errX(0),218],[errX(0),650]],'#8b9191',2,[7,7]);[-10,0,10].forEach(v=>T(minus(v),errX(v),686,26,G,mid));T('error of all such distances in pm, mean ± standard deviation',1865,728,26,G,end)});
 [['OmniMic',A],['Atomap',W]].forEach(([n,col],j)=>lift(q(4.9+j*.3,5.35+j*.3),()=>{const X=990+j*450;T(D.col.err[j].toFixed(1)+' pm',X,878,104,col,{...big,w:600});T(`${n}, position error`,X,926,30,W);T(j?`F1 ${D.col.f1[j].toFixed(3)} for finding columns`:'every column found, F1 '+D.col.f1[j].toFixed(3),X,964,27,G)}));
 al(q(5.9,6.3),()=>T('100 simulated images not used in training. Errors of found columns.',990,1010,25,G));
 al(q(5.9,6.3),()=>T('Atomap: best of 12 settings we tried.',990,1044,25,G))};

//# carbon
HOLD['38']=2;
S['38']=t=>{const q=(a,b)=>e(t,a,b),C=one.carbon,open=q(0,.72),side=q(.36,.72);
 // Part the image and its numbers along their gutter.
 if(open<1)for(const s of [-1,1])al(1-open,()=>{c.translate(s*425*open,0);c.beginPath();c.rect(s<0?0:950,0,s<0?950:970,1080);c.clip();S['5'](99)});
 al(q(.06,.36),()=>box(585,140,705,905,null,{fill:'#000',r:22}));
 al(q(.12,.62),()=>{base({flow:0,token:1,given:0},{...ALL,desc:side,given:side,out:side},545);name()});
 al(side,()=>{T('Maps',out,182,28,N);slot(1);labels(1,out,667,out,1018);fields(C)});
 lift(q(.39,.74),()=>title(TASK.carbon));lift(q(.56,.97),()=>{for(let j=0;j<3;j++)carbon(j);T('Images: carbon film, simulated',60,182)});
 lift(q(.83,1.21),()=>ask(C));al(q(.73,1),()=>tokens(C,signalB(C,t,1.2,'token')));
 table(q(2.24,2.5),(t-2.45)/.1)};

//# defect
LEN['6a']=4;HOLD['6a']=2;
S['6a']=t=>{const q=(a,b)=>e(t,a,b),O=one.carbon,C=one.defect,o=1-q(0,.35),i=q(.16,.8),w=q(.58,1.1),f=q(1.04,1.62),m=q(2.73,2.98);
 base({flow:f,token:1-f,given:0},ALL,mix(545,404,q(.5,.8)));name();al(o,()=>table(1,99));
 al(1-q(2.6,2.8),()=>T('Maps',out,182,28,tint(N,W,f)));slot(1-m);labels(1-f,mix(out,out+10,i),mix(667,810,i),mix(out,out+10,i),mix(1018,852,i));fields(O,C,i);
 lift(o,()=>title(TASK.carbon),-14);lift(q(.26,.65),()=>title(C.title));
 c.save();c.beginPath();c.rect(60,145,483,400);c.clip();c.translate(-483*i,0);if(i<1)for(let j=0;j<3;j++)carbon(j);c.translate(483,0);if(i>0)inside(60,yMap,340,C.draw);c.restore();
 lift(1-2*i,()=>T('Images: carbon film, simulated',60,182),-9);lift(2*i-1,()=>T(C.image,60,182),9);
 al(1-i,()=>tokens(O));al(i,()=>tokens(C,signalB(C,t,1.62,'flow')));lift(1-2*w,()=>ask(O),-12);lift(2*w-1,()=>ask(C),12);
 defectAnswer(m,lin(t,2.9,3.44),lin(t,3.36,3.98))};
//# notes
 '3':'Task 1.20, distances between atoms in indium selenide. One noisy image goes in, and the flow head marks the centre of every atomic column.',
 '5':'From the centres we measure distances in a layer, between layers and across the gap. On 100 new simulated images the average position error is 1.5 picometres. Atomap, as we tuned it, gets 6.4.',
 '38':'Task 3.8. Same weights, new question: the token head reads ten lens errors from three images of a carbon film.',
