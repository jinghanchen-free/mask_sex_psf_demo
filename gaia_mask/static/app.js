const $=id=>document.getElementById(id);
const viewer=$('viewer'), imageCanvas=$('imageCanvas'), overlayCanvas=$('overlayCanvas');
const imageCtx=imageCanvas.getContext('2d'), overlayCtx=overlayCanvas.getContext('2d');
const state={band:null,cx:0,cy:0,spp:1,fitSpp:1,bands:{},sources:[],selected:null,drag:null,renderSerial:0};
let renderTimer=null, sourceTimer=null;

function setStatus(text,error=false){$('status').textContent=text;$('status').classList.toggle('error',error)}
async function api(url,options){const r=await fetch(url,options);const kind=r.headers.get('content-type')||'';const value=kind.includes('json')?await r.json():await r.blob();if(!r.ok)throw new Error(value.error||r.statusText);return value}
function payload(body){return{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}}
function dimensions(){return{w:Math.max(320,Math.floor(viewer.clientWidth)),h:Math.max(240,Math.floor(viewer.clientHeight))}}
function setCanvases(){const {w,h}=dimensions();for(const c of[imageCanvas,overlayCanvas]){if(c.width!==w)c.width=w;if(c.height!==h)c.height=h}}
function bandInfo(){return state.bands[state.band]}
function clampCenter(){const b=bandInfo();if(!b)return;const {w,h}=dimensions();const hw=w*state.spp/2,hh=h*state.spp/2;state.cx=Math.max(-hw,Math.min(b.width-1+hw,state.cx));state.cy=Math.max(-hh,Math.min(b.height-1+hh,state.cy))}
function updateFields(updateWorld=true){
  $('centerX').value=state.cx.toFixed(1);$('centerY').value=state.cy.toFixed(1);$('spp').textContent=state.spp.toFixed(state.spp<2?3:2);
  if(updateWorld)updateWorldCenter();
}
async function updateWorldCenter(){if(!state.band)return;const token=`${state.band}-${state.cx.toFixed(2)}-${state.cy.toFixed(2)}`;updateWorldCenter.token=token;try{const q=new URLSearchParams({band:state.band,x:state.cx,y:state.cy});const d=await api('/api/coordinate?'+q);if(updateWorldCenter.token===token)$('worldCenter').textContent=`${d.ra.toFixed(6)}° / ${d.dec.toFixed(6)}°`}catch(e){$('worldCenter').textContent='—'}}
function screenToPixel(sx,sy){const {w,h}=dimensions();return{x:state.cx+(sx-w/2)*state.spp,y:state.cy-(sy-h/2)*state.spp}}
function pixelToScreen(x,y){const {w,h}=dimensions();return{x:w/2+(x-state.cx)/state.spp,y:h/2-(y-state.cy)/state.spp}}

async function render(){
  if(!state.band)return;setCanvases();clampCenter();updateFields();const {w,h}=dimensions();const serial=++state.renderSerial;$('loading').style.display='block';
  const q=new URLSearchParams({band:state.band,cx:state.cx,cy:state.cy,spp:state.spp,width:w,height:h,p_low:$('pLow').value,p_high:$('pHigh').value,stretch:$('stretch').value});
  try{const blob=await api('/api/render?'+q);if(serial!==state.renderSerial)return;const bitmap=await createImageBitmap(blob);imageCtx.clearRect(0,0,w,h);imageCtx.imageSmoothingEnabled=state.spp>1.25;imageCtx.drawImage(bitmap,0,0,w,h);bitmap.close();setStatus(`${state.band} · ${bandInfo().width} × ${bandInfo().height} · 原始 LSB FITS`);scheduleSources(0)}
  catch(e){setStatus(e.message,true)}finally{if(serial===state.renderSerial)$('loading').style.display='none'}
}
function scheduleRender(delay=80){clearTimeout(renderTimer);renderTimer=setTimeout(render,delay)}
function scheduleSources(delay=80){clearTimeout(sourceTimer);sourceTimer=setTimeout(loadSources,delay)}
async function loadSources(){
  if(!state.band||!$('showSources').checked){state.sources=[];drawOverlay();return}const {w,h}=dimensions();
  const q=new URLSearchParams({band:state.band,cx:state.cx,cy:state.cy,spp:state.spp,width:w,height:h,gmax:$('gMax').value});
  try{const d=await api('/api/sources?'+q);state.sources=d.sources;drawOverlay();if(d.limited)setStatus(`当前视野有 ${d.total} 个源，仅显示最亮的 ${d.sources.length} 个`)}catch(e){setStatus(e.message,true)}
}
function maskSize(source){const delta=Number($('refMag').value)-source.g;const scale=Math.pow(Number($('growth').value),delta);return{halo:Number($('haloRadius').value)*scale,length:Number($('spikeLength').value)*scale,width:Number($('spikeWidth').value)*scale}}
function drawMaskOutline(ctx,p,m,chosen){
  const radius=m.halo/state.spp,length=m.length/state.spp,halfWidth=m.width/(2*state.spp);
  const n=Math.max(0,Math.floor(Number($('axes').value))),base=Number($('angle').value)*Math.PI/180;
  ctx.save();ctx.strokeStyle='#fff';ctx.lineWidth=chosen?1.8:1;ctx.globalAlpha=.92;ctx.lineJoin='round';ctx.lineCap='round';
  if(!(length>0&&halfWidth>0&&n>0)){
    if(radius>0){ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.stroke()}
    ctx.restore();return;
  }
  const arms=[];
  for(let k=0;k<n;k++)for(let side=0;side<2;side++){
    const phi=-(base+k*Math.PI/n)+side*Math.PI;
    arms.push((phi%(2*Math.PI)+2*Math.PI)%(2*Math.PI));
  }
  if(radius<=0){
    for(let k=0;k<n;k++){
      const phi=-(base+k*Math.PI/n),d={x:Math.cos(phi),y:Math.sin(phi)},q={x:-d.y,y:d.x};
      ctx.beginPath();ctx.moveTo(p.x-d.x*length+q.x*halfWidth,p.y-d.y*length+q.y*halfWidth);
      ctx.lineTo(p.x+d.x*length+q.x*halfWidth,p.y+d.y*length+q.y*halfWidth);
      ctx.lineTo(p.x+d.x*length-q.x*halfWidth,p.y+d.y*length-q.y*halfWidth);
      ctx.lineTo(p.x-d.x*length-q.x*halfWidth,p.y-d.y*length-q.y*halfWidth);ctx.closePath();ctx.stroke();
    }
    ctx.restore();return;
  }
  const hw=Math.min(halfWidth,radius),join=Math.sqrt(Math.max(0,radius*radius-hw*hw));
  const opening=Math.asin(Math.min(1,hw/radius)),gaps=[];
  for(const phi of arms){
    if(length<=join)continue;
    const d={x:Math.cos(phi),y:Math.sin(phi)},q={x:-d.y,y:d.x};
    ctx.beginPath();
    ctx.moveTo(p.x+d.x*join+q.x*hw,p.y+d.y*join+q.y*hw);
    ctx.lineTo(p.x+d.x*length+q.x*halfWidth,p.y+d.y*length+q.y*halfWidth);
    ctx.lineTo(p.x+d.x*length-q.x*halfWidth,p.y+d.y*length-q.y*halfWidth);
    ctx.lineTo(p.x+d.x*join-q.x*hw,p.y+d.y*join-q.y*hw);ctx.stroke();
    let a=phi-opening,b=phi+opening;
    while(a<0){a+=2*Math.PI;b+=2*Math.PI}while(a>=2*Math.PI){a-=2*Math.PI;b-=2*Math.PI}
    if(b>2*Math.PI){gaps.push([a,2*Math.PI],[0,b-2*Math.PI])}else gaps.push([a,b]);
  }
  if(!gaps.length){ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.stroke();ctx.restore();return}
  gaps.sort((a,b)=>a[0]-b[0]);const merged=[];
  for(const gap of gaps){const last=merged[merged.length-1];if(last&&gap[0]<=last[1])last[1]=Math.max(last[1],gap[1]);else merged.push(gap.slice())}
  let cursor=0;ctx.beginPath();
  for(const gap of merged){if(gap[0]>cursor){ctx.moveTo(p.x+radius*Math.cos(cursor),p.y+radius*Math.sin(cursor));ctx.arc(p.x,p.y,radius,cursor,gap[0])}cursor=Math.max(cursor,gap[1])}
  if(cursor<2*Math.PI){ctx.moveTo(p.x+radius*Math.cos(cursor),p.y+radius*Math.sin(cursor));ctx.arc(p.x,p.y,radius,cursor,2*Math.PI)}ctx.stroke();ctx.restore();
}
function drawOverlay(){
  setCanvases();const {w,h}=dimensions();overlayCtx.clearRect(0,0,w,h);if(!$('showSources').checked)return;
  const selectedId=state.selected?.id;
  for(const s of state.sources){const p=pixelToScreen(s.x,s.y);if(p.x<-20||p.y<-20||p.x>w+20||p.y>h+20)continue;const chosen=s.id===selectedId;
    if($('showMask').checked)drawMaskOutline(overlayCtx,p,maskSize(s),chosen);
    overlayCtx.beginPath();overlayCtx.fillStyle=chosen?'#ff6577':'#ffd166';overlayCtx.arc(p.x,p.y,chosen?4:2.4,0,Math.PI*2);overlayCtx.fill();
  }
}
function fitView(){const b=bandInfo(),{w,h}=dimensions();if(!b)return;state.cx=(b.width-1)/2;state.cy=(b.height-1)/2;state.fitSpp=Math.max(b.width/w,b.height/h);state.spp=state.fitSpp;scheduleRender(0)}
function zoomAt(factor,sx,sy){if(!state.band)return;const before=screenToPixel(sx,sy),old=state.spp;state.spp=Math.max(.05,Math.min(state.fitSpp*8,old*factor));const {w,h}=dimensions();state.cx=before.x-(sx-w/2)*state.spp;state.cy=before.y+(sy-h/2)*state.spp;scheduleRender(50)}
function selectSource(s){state.selected=s;$('centerSelected').disabled=!s;$('selected').textContent=s?`Gaia ${s.id} · G ${s.g.toFixed(3)} · X ${s.x.toFixed(2)} · Y ${s.y.toFixed(2)} · RA ${s.ra.toFixed(7)} · Dec ${s.dec.toFixed(7)}`:'点击图中的 Gaia 标记。';drawOverlay()}
function nearestSource(sx,sy){let best=null,dist=12;for(const s of state.sources){const p=pixelToScreen(s.x,s.y),d=Math.hypot(p.x-sx,p.y-sy);if(d<dist){dist=d;best=s}}return best}

overlayCanvas.addEventListener('pointerdown',e=>{overlayCanvas.setPointerCapture(e.pointerId);state.drag={x:e.offsetX,y:e.offsetY,cx:state.cx,cy:state.cy,moved:false};viewer.classList.add('dragging')});
overlayCanvas.addEventListener('pointermove',e=>{const p=screenToPixel(e.offsetX,e.offsetY);$('cursor').textContent=`X ${p.x.toFixed(1)} · Y ${p.y.toFixed(1)}`;if(!state.drag)return;const dx=e.offsetX-state.drag.x,dy=e.offsetY-state.drag.y;if(Math.hypot(dx,dy)>3)state.drag.moved=true;state.cx=state.drag.cx-dx*state.spp;state.cy=state.drag.cy+dy*state.spp;imageCanvas.style.transform=`translate(${dx}px,${dy}px)`;updateFields(false);drawOverlay()});
overlayCanvas.addEventListener('pointerup',e=>{if(!state.drag)return;const moved=state.drag.moved;state.drag=null;imageCanvas.style.transform='';viewer.classList.remove('dragging');if(moved)scheduleRender(0);else selectSource(nearestSource(e.offsetX,e.offsetY))});
overlayCanvas.addEventListener('wheel',e=>{e.preventDefault();zoomAt(Math.exp(e.deltaY*.0015),e.offsetX,e.offsetY)},{passive:false});
overlayCanvas.addEventListener('dblclick',e=>{const p=screenToPixel(e.offsetX,e.offsetY);state.cx=p.x;state.cy=p.y;scheduleRender(0)});

$('zoomIn').onclick=()=>{const{w,h}=dimensions();zoomAt(.5,w/2,h/2)};$('zoomOut').onclick=()=>{const{w,h}=dimensions();zoomAt(2,w/2,h/2)};$('fit').onclick=fitView;
$('applyCenter').onclick=()=>{state.cx=Number($('centerX').value);state.cy=Number($('centerY').value);scheduleRender(0)};
$('centerSelected').onclick=()=>{if(state.selected){state.cx=state.selected.x;state.cy=state.selected.y;scheduleRender(0)}};
$('band').onchange=()=>{state.band=$('band').value;selectSource(null);fitView()};
for(const id of['stretch','pLow','pHigh'])$(id).addEventListener('change',()=>scheduleRender(0));
for(const id of['showSources','gMax'])$(id).addEventListener('change',()=>scheduleSources(0));
for(const id of['showMask','refMag','haloRadius','spikeLength','spikeWidth','growth','axes','angle'])$(id).addEventListener('change',drawOverlay);

async function refreshState(useCurrent=true){const d=await api('/api/state');state.bands=d.bands;const names=Object.keys(d.bands);$('band').innerHTML=names.map(x=>`<option>${x}</option>`).join('');if(!useCurrent||!names.includes(state.band))state.band=names.includes('VIS')?'VIS':names[0];$('band').value=state.band||'';$('imagePath').value=d.defaults.images.VIS;$('catalogPath').value=d.catalog?.path||d.defaults.catalog;if(state.band)fitView();else setStatus('请导入 FITS 图像',true)}
$('loadDefaults').onclick=async()=>{try{setStatus('正在载入默认数据…');await api('/api/load-defaults',payload({}));await refreshState(false)}catch(e){setStatus(e.message,true)}};
$('loadImage').onclick=async()=>{try{await api('/api/load-image',payload({band:$('importBand').value,path:$('imagePath').value}));await refreshState(false)}catch(e){setStatus(e.message,true)}};
$('loadCatalog').onclick=async()=>{try{const d=await api('/api/load-catalog',payload({path:$('catalogPath').value}));setStatus(`已载入 ${d.count} 个 Gaia 源`);scheduleSources(0)}catch(e){setStatus(e.message,true)}};
$('exportConfig').onclick=()=>{const config={band:state.band,center_x:state.cx,center_y:state.cy,pixels_per_screen_pixel:state.spp,stretch:$('stretch').value,percentiles:[Number($('pLow').value),Number($('pHigh').value)],g_max:Number($('gMax').value),mask:{reference_mag:Number($('refMag').value),halo_radius_pix:Number($('haloRadius').value),spike_length_pix:Number($('spikeLength').value),spike_width_pix:Number($('spikeWidth').value),growth_per_mag:Number($('growth').value),n_axes:Number($('axes').value),angle_deg:Number($('angle').value)}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(config,null,2)],{type:'application/json'}));a.download='vis.json';a.click();URL.revokeObjectURL(a.href)};
window.addEventListener('resize',()=>scheduleRender(120));
refreshState(false).catch(e=>setStatus(e.message,true));
