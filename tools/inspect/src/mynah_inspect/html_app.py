"""Self-contained interactive page: lane graph (pan / zoom / expand blocks / search) + side panel."""

HTML_APP = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ · inspector</title>
<style>
:root{--bg:#0b0f17;--bg2:#111726;--panel:#131a2a;--card:#182033;--fg:#e6e9f2;--mut:#8b93a7;--line:#263049;
--edge:#3b4766;--acc:#5eead4;--sel:#facc15;--grid:#151c2c;
--attention:#a78bfa;--ssm:#fbbf24;--mlp:#fb923c;--moe:#f472b6;--conv:#60a5fa;--norm:#94a3b8;--embedding:#2dd4bf;
--head:#f87171;--codebook:#22d3ee;--linear:#4ade80;--buffer:#64748b;--other:#9ca3af;--block:#c4b5fd}
:root[data-theme=light]{--bg:#f6f7fb;--bg2:#eef0f6;--panel:#ffffff;--card:#f6f7fb;--fg:#151a26;--mut:#5d6578;--line:#dde1ea;
--edge:#aab3c7;--acc:#0f766e;--sel:#b45309;--grid:#e9ecf3;
--attention:#7c3aed;--ssm:#b45309;--mlp:#c2410c;--moe:#be185d;--conv:#2563eb;--norm:#64748b;--embedding:#0f766e;
--head:#dc2626;--codebook:#0e7490;--linear:#15803d;--buffer:#475569;--other:#6b7280;--block:#6d28d9}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);
font:13px/1.45 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.app{display:grid;grid-template-rows:auto 1fr;height:100vh}
header{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:12px 18px;border-bottom:1px solid var(--line);background:var(--bg2)}
.brand{display:flex;flex-direction:column;min-width:0}.kicker{font-size:10.5px;letter-spacing:.14em;color:var(--mut);text-transform:uppercase}
h1{margin:0;font-size:19px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:52vw}
h1 .org{color:var(--mut);font-weight:500}
.sp{flex:1}.tabs{display:flex;gap:6px;flex-wrap:wrap}
button,.btn{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font:inherit;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{border-color:var(--acc);color:var(--acc)}
input#q{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:7px 10px;width:220px;font:inherit}
main{display:grid;grid-template-columns:1fr 400px;min-height:0}
#stage{position:relative;overflow:hidden;background:var(--bg);background-image:radial-gradient(var(--grid) 1px,transparent 1px);background-size:22px 22px;cursor:grab}
#stage.drag{cursor:grabbing}svg#g{width:100%;height:100%;display:block}
.ctrl{position:absolute;right:12px;bottom:12px;display:flex;gap:6px}.ctrl button{width:34px;height:34px;padding:0}
.hint{position:absolute;left:12px;bottom:12px;color:var(--mut);font-size:11px;cursor:pointer;background:color-mix(in srgb,var(--bg) 80%,transparent);padding:6px 9px;border-radius:8px;border:1px solid var(--line);max-width:60%}
aside{border-left:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;min-height:0}
.ptabs{display:flex;gap:4px;padding:10px 12px;border-bottom:1px solid var(--line)}
.ptabs button{flex:1;padding:6px 4px;font-size:12px}
.pbody{overflow:auto;padding:14px 16px 40px}
.pbody h2{font-size:15px;margin:0 0 4px}.pbody h3{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:18px 0 8px}
.stats{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin:10px 0}
table{border-collapse:collapse;width:100%}td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;font-size:12px}
th{color:var(--mut);font-weight:500}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.tag{display:inline-block;font:700 10px ui-monospace,monospace;border-radius:4px;padding:0 5px;margin-left:5px;border:1px solid;vertical-align:1px}
.tV{color:#34d399;border-color:#34d399}.tR{color:#fbbf24;border-color:#fbbf24}.tH{color:#fb7185;border-color:#fb7185}.tU{color:var(--mut);border-color:var(--mut)}.tM{color:#818cf8;border-color:#818cf8}
.legend{display:grid;grid-template-columns:1fr 1fr;gap:4px 10px;font-size:12px}.legend span.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.donut{display:flex;gap:14px;align-items:center}
.pat{display:flex;flex-wrap:wrap;gap:2px;margin:6px 0}.pat i{width:11px;height:11px;border-radius:2px;display:block}
.chip{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:1px 8px;margin:2px 4px 2px 0;font-size:11.5px;color:var(--mut)}
.node{cursor:pointer}.node text{pointer-events:none}.lt{font:600 13px Inter,system-ui,sans-serif;fill:var(--fg)}.ls{font:11px ui-monospace,monospace;fill:var(--mut)}
.nl{font:600 12px ui-monospace,monospace;fill:var(--fg)}.ns{font:10.5px ui-monospace,monospace;fill:var(--mut)}
.el{font:10.5px ui-monospace,monospace;fill:var(--mut)}
.dim{opacity:.32}
@media (max-width:900px){main{grid-template-columns:1fr;grid-template-rows:62vh auto}aside{border-left:0;border-top:1px solid var(--line)}h1{max-width:90vw}input#q{width:100%}}
</style></head><body><div class="app">
<header><div class="brand"><div class="kicker">Interactive model view · mynah-inspect</div><h1 id="ttl"></h1></div>
<div class="tabs" id="utabs"></div><div class="sp"></div><input id="q" placeholder="Search modules (regex)…" autocomplete="off">
<button id="exp" title="expand / collapse all repeated blocks">Expand blocks</button><button id="theme" title="toggle theme">◐</button></header>
<main><div id="stage"><svg id="g"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--edge)"/></marker>
<marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--acc)"/></marker></defs><g id="vp"></g></svg>
<div class="hint" id="hint"></div><div class="ctrl"><button id="zi">+</button><button id="zo">−</button><button id="fit" title="fit">⤢</button></div></div>
<aside><div class="ptabs"><button data-t="ov" class="on">Overview</button><button data-t="nd">Node</button><button data-t="cf">Config</button><button data-t="tr" id="trtab" style="display:none">Trace</button><button data-t="ab">About</button></div><div class="pbody" id="pb"></div></aside></main></div>
<script>
const R=__DATA__,G=__GRAPH__;
const TAG={OBSERVED:"V",SOURCE_VERIFIED:"V",REPORTED:"R",HYPOTHESIS:"H",UNKNOWN:"U",MEASURED:"M"};
const $=s=>document.querySelector(s),esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const H=n=>n==null?"?":n>=1e9?(n/1e9).toFixed(2)+"B":n>=1e6?(n/1e6).toFixed(1)+"M":n>=1e3?(n/1e3).toFixed(1)+"K":""+n;
const tag=(ev,why)=>`<span class="tag t${TAG[ev]||ev}" title="${esc(ev+(why?": "+why:""))}">${TAG[ev]||ev}</span>`;
const KINDS=["attention","ssm","mlp","moe","conv","embedding","head","codebook","linear","norm","buffer","other"];
const col=k=>`var(--${KINDS.includes(k)?k:(k==="block"?"block":"other")})`;
function blockKind(n){const l=(n.types||[]).map(t=>t.label).join(" ");return /MoE/.test(l)?"moe":/ssm/.test(l)?"ssm":/conformer/.test(l)?"conv":/transformer|attention/.test(l)?"attention":/ffn/.test(l)?"mlp":/conv/.test(l)?"conv":/codebook/.test(l)?"codebook":"block"}
const TCOL=["#60a5fa","#fbbf24","#a78bfa","#f472b6","#34d399","#fb923c","#22d3ee","#f87171","#c084fc","#facc15"];
// theme
try{const t=localStorage.getItem("mi-theme");if(t)document.documentElement.dataset.theme=t}catch(e){}
$("#theme").onclick=()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==="light"?"dark":"light";try{localStorage.setItem("mi-theme",r.dataset.theme)}catch(e){}};
const [org,...rest]=R.model.split("/");$("#ttl").innerHTML=rest.length?`<span class="org">${esc(org)}/</span>${esc(rest.join("/"))}`:esc(R.model);
let U=0,expanded=new Set(),sel=null,allExp=/expand/.test(location.hash),view={x:40,y:30,k:1},hits=new Set();
$("#utabs").innerHTML=G.units.length>1?G.units.map((u,i)=>`<button data-u="${i}">${esc(u.name)} · ${H(u.params)}</button>`).join(""):"";
document.querySelectorAll("#utabs button").forEach(b=>b.onclick=()=>{U=+b.dataset.u;sel=null;expanded.clear();draw(true);panel("ov")});
// ---------- layout ----------
const LW=240,GAP=70,NH=44,OH=26,VG=16,TOP=64,SL=110,RG=84;
function layout(){const u=G.units[U],pos={},lanes=[],rows=[];let y0=34,maxW=0;
 const stages=[...new Set(u.lanes.map(l=>l.stage))].sort((a,b)=>a-b);
 stages.forEach(si=>{const ls=u.lanes.filter(l=>l.stage===si);let rowBottom=y0+TOP;
  ls.forEach((l,i)=>{const x=SL+i*(LW+GAP);let y=y0+TOP;const items=[];
   l.nodes.forEach(n=>{const h=n.type==="block"?NH+12:NH;items.push({n,x,y,w:LW,h});pos[n.id]={x,y,w:LW,h};y+=h;
    if(n.type==="block"&&(expanded.has(n.id)||allExp)){y+=8;n.types.forEach((t,ti)=>{items.push({hdr:t,x:x+10,y,w:LW-10,h:20,ti});y+=22;
      t.ops.forEach(o=>{items.push({op:o,parent:n,x:x+16,y,w:LW-16,h:OH});y+=OH+4})});}
    y+=VG});
   lanes.push({l,x,y0,items,bottom:y});rowBottom=Math.max(rowBottom,y);maxW=Math.max(maxW,x+LW)});
  rows.push({si,y0,bottom:rowBottom,n:ls.length});y0=rowBottom+RG});
 return {u,lanes,pos,rows,maxY:y0,maxW}}
function trunc(s,n){return s.length>n?"…"+s.slice(-(n-1)):s}
function draw(fit){const L=layout(),g=$("#vp");let s="";
 const lanePos={};L.lanes.forEach(({l,x,y0,bottom,items})=>{const f=items.find(i=>i.n);lanePos[l.id]={x,y:f?f.y+f.h/2+30:y0+TOP,bottom}});
 L.rows.forEach((r,i)=>{s+=`<text class="ls" x="${SL-10}" y="${r.y0-12}" style="letter-spacing:.14em;text-transform:uppercase;fill:var(--acc);font-weight:600">${esc(G.stages[r.si])}</text><line x1="0" x2="${L.maxW}" y1="${r.y0-6}" y2="${r.y0-6}" stroke="var(--line)" stroke-dasharray="2 6"/>`;
  if(i<L.rows.length-1)s+=`<path d="M${SL/2-20},${r.bottom+12} L${SL/2-20},${r.bottom+RG-22}" stroke="var(--edge)" stroke-width="1.5" marker-end="url(#ar)"/><text class="ls" x="${SL/2-12}" y="${r.bottom+RG/2-4}">stage order (H)</text>`});
 L.lanes.forEach(({l,x,y0,items,bottom})=>{
  s+=`<rect x="${x-10}" y="${y0}" width="${LW+20}" height="${bottom-y0+6}" rx="14" fill="var(--bg2)" stroke="var(--line)"/>`;
  s+=`<text class="lt" x="${x}" y="${y0+22}">${esc(trunc(l.title,24))}</text><text class="ls" x="${x}" y="${y0+40}">${esc(trunc(l.group?l.group+".":"",22))}${H(l.params)} · ${(l.share*100).toFixed(1)}%</text>`;
  if(l.role)s+=`<text class="ls" x="${x}" y="${y0+55}" style="fill:var(--acc)">${esc(l.role)} (H)</text>`;
  let prev=null;items.forEach(it=>{if(it.n){if(prev)s+=`<line x1="${x+LW/2}" y1="${prev.y+prev.h}" x2="${x+LW/2}" y2="${it.y}" stroke="var(--edge)" stroke-width="1.3" marker-end="url(#ar)"/>`;prev=it}});
  items.forEach(it=>{
   if(it.n){const n=it.n,k=n.type==="block"?blockKind(n):n.kind,isSel=sel&&sel.id===n.id,dim=(n.executed===false)||(hits.size&&!hits.has(n.id));
    s+=`<g class="node${dim?" dim":""}" data-id="${esc(n.id)}"><rect x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="9" fill="${col(k)}" fill-opacity=".14" stroke="${isSel?"var(--sel)":col(k)}" stroke-width="${isSel?2.4:1.2}"/>`;
    s+=`<rect x="${it.x}" y="${it.y}" width="4" height="${it.h}" rx="2" fill="${col(k)}"/>`;
    const lab=n.type==="block"?`${n.label} ×${n.count}`:n.label;
    s+=`<text class="nl" x="${it.x+12}" y="${it.y+17}">${esc(trunc(lab,28))}</text>`;
    const sub=n.type==="block"?`${H(n.params)} · ${n.types.length} type${n.types.length>1?"s":""} · ${expanded.has(n.id)||allExp?"▾":"▸"} ops`:`${H(n.params)}${n.shape?" · "+n.shape:""} · ${n.kind}`;
    s+=`<text class="ns" x="${it.x+12}" y="${it.y+32}">${esc(trunc(sub,34))}</text>`;
    if(n.type==="block"){const cells=n.pattern.length,cw=Math.min(8,(it.w-24)/cells);[...n.pattern].forEach((c,i)=>{s+=`<rect x="${it.x+12+i*cw}" y="${it.y+it.h-9}" width="${Math.max(1,cw-1)}" height="5" rx="1" fill="${TCOL[c.charCodeAt(0)-65]||"#888"}"/>`})}
    if(n.executed===true)s+=`<circle cx="${it.x+it.w-10}" cy="${it.y+10}" r="4" fill="#34d399"><title>executed in trace</title></circle>`;
    s+=`</g>`}
   else if(it.hdr){s+=`<rect x="${it.x}" y="${it.y+5}" width="9" height="9" rx="2" fill="${TCOL[it.ti]}"/><text class="ns" x="${it.x+14}" y="${it.y+13}">type ${it.hdr.type} ×${it.hdr.count} · ${esc(trunc(it.hdr.label,24))} · ${H(it.hdr.params_each)}</text>`}
   else if(it.op){const o=it.op,hit=hits.size&&hits.has(it.parent.id+"::"+o.label);
    s+=`<g class="node${hits.size&&!hit?" dim":""}" data-id="${esc(it.parent.id)}" data-op="${esc(o.label)}"><rect x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}" rx="6" fill="${col(o.kind)}" fill-opacity=".10" stroke="${col(o.kind)}" stroke-opacity=".75"/>`+
      `<text class="ns" x="${it.x+8}" y="${it.y+17}" style="fill:var(--fg)">${esc(trunc(o.label,22))}</text><text class="ns" x="${it.x+it.w-8}" y="${it.y+17}" text-anchor="end">${esc(o.shape||H(o.params))}</text></g>`}})});
 // seam edges (H), drawn behind the nodes
 let es="";(L.u.edges||[]).forEach(e=>{let a,b;
  if(e.from_lane){const lp=lanePos[e.from_lane],t=L.pos[e.to];if(!lp||!t)return;a={x:lp.x+LW,y:lp.y-30};b={x:t.x,y:t.y+t.h/2};if(lp.x>t.x){a={x:lp.x,y:lp.y-30};b={x:t.x+LW,y:t.y+t.h/2}}}
  else{const f=L.pos[e.from],lp=lanePos[e.to_lane];if(!f||!lp)return;a={x:f.x+LW,y:f.y+f.h/2};b={x:lp.x,y:lp.y-30};if(lp.x<f.x){a={x:f.x,y:f.y+f.h/2};b={x:lp.x+LW,y:lp.y-30}}}
  const dx=Math.max(60,Math.abs(b.x-a.x)/2)*(b.x>=a.x?1:-1);es+=`<path d="M${a.x},${a.y} C${a.x+dx},${a.y} ${b.x-dx},${b.y} ${b.x},${b.y}" fill="none" stroke="var(--acc)" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#ar2)" opacity=".85"><title>candidate seam (H): width ${e.label}</title></path>`;
  es+=`<text class="el" x="${(a.x+b.x)/2}" y="${(a.y+b.y)/2-6}" text-anchor="middle" style="fill:var(--acc)">${esc(e.label)} · H</text>`});
 g.innerHTML=es+s;g.querySelectorAll(".node").forEach(el=>el.onclick=ev=>{ev.stopPropagation();const n=findNode(el.dataset.id);if(!n)return;
  if(n.type==="block"&&!el.dataset.op){expanded.has(n.id)?expanded.delete(n.id):expanded.add(n.id)}sel=n;sel._op=el.dataset.op||null;draw();panel("nd")});
 $("#hint").onclick=()=>$("#hint").style.display="none";$("#hint").innerHTML=`<b>✕</b> Columns = components; order inside a column follows name cues, not a traced execution order. Dashed = candidate seam (H). Click a block to expand its ops. ${R.trace?"Green dot = executed in trace; faded = not executed.":""}`;
 if(fit)fitView(L);apply()}
function findNode(id){for(const l of G.units[U].lanes)for(const n of l.nodes)if(n.id===id)return n;return null}
// ---------- pan / zoom ----------
const st=$("#stage");function apply(){$("#vp").setAttribute("transform",`translate(${view.x},${view.y}) scale(${view.k})`)}
function fitView(L){const w=L.maxW+20,h=L.maxY+20,W=st.clientWidth,Hh=st.clientHeight;view.k=Math.max(.55,Math.min(1.1,(W-40)/w));view.x=Math.max(16,(W-w*view.k)/2);view.y=16;apply()}
st.addEventListener("wheel",e=>{e.preventDefault();const r=st.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,f=Math.exp(-e.deltaY*.0015),k=Math.max(.15,Math.min(3,view.k*f));
 view.x=mx-(mx-view.x)*k/view.k;view.y=my-(my-view.y)*k/view.k;view.k=k;apply()},{passive:false});
let drag=null;st.addEventListener("pointerdown",e=>{if(e.target.closest(".node"))return;drag={x:e.clientX,y:e.clientY,vx:view.x,vy:view.y};st.classList.add("drag");st.setPointerCapture(e.pointerId)});
st.addEventListener("pointermove",e=>{if(!drag)return;view.x=drag.vx+e.clientX-drag.x;view.y=drag.vy+e.clientY-drag.y;apply()});
st.addEventListener("pointerup",()=>{drag=null;st.classList.remove("drag")});
$("#zi").onclick=()=>{view.k=Math.min(3,view.k*1.2);apply()};$("#zo").onclick=()=>{view.k=Math.max(.15,view.k/1.2);apply()};$("#fit").onclick=()=>fitView(layout());
$("#exp").onclick=()=>{allExp=!allExp;$("#exp").classList.toggle("on",allExp);if(!allExp)expanded.clear();draw()};
$("#q").addEventListener("input",e=>{hits=new Set();let rx;const v=e.target.value.trim();if(v){try{rx=new RegExp(v,"i")}catch(_){return}
 G.units[U].lanes.forEach(l=>l.nodes.forEach(n=>{if(rx.test(n.path)||rx.test(n.label))hits.add(n.id);(n.types||[]).forEach(t=>t.ops.forEach(o=>{if(rx.test(o.label)){hits.add(n.id);hits.add(n.id+"::"+o.label);expanded.add(n.id)}}))}))}draw()});
// ---------- panel ----------
document.querySelectorAll(".ptabs button").forEach(b=>b.onclick=()=>panel(b.dataset.t));
function donut(k0){const kinds=Object.fromEntries(Object.entries(k0).sort((a,b)=>b[1]-a[1]));const tot=Object.values(kinds).reduce((a,b)=>a+b,0)||1;let a=-Math.PI/2,s="";const R0=58,R1=36,cx=64,cy=64;
 Object.entries(kinds).forEach(([k,v])=>{const f=v/tot;if(f<=0)return;const a2=a+f*2*Math.PI-(f>=1?1e-4:0),la=f>.5?1:0;
  const p=(r,t)=>`${cx+r*Math.cos(t)},${cy+r*Math.sin(t)}`;s+=`<path d="M${p(R0,a)} A${R0},${R0} 0 ${la} 1 ${p(R0,a2)} L${p(R1,a2)} A${R1},${R1} 0 ${la} 0 ${p(R1,a)}z" fill="${col(k)}"><title>${k} ${(f*100).toFixed(1)}%</title></path>`;a=a2});
 return `<div class="donut"><svg width="128" height="128" viewBox="0 0 128 128">${s}<text x="64" y="62" text-anchor="middle" class="nl">${H(tot)}</text><text x="64" y="77" text-anchor="middle" class="ns">params</text></svg>
 <div class="legend" style="grid-template-columns:1fr">${Object.entries(kinds).slice(0,9).map(([k,v])=>`<div><span class="sw" style="background:${col(k)}"></span>${k} <span class="stats">${(v/tot*100).toFixed(1)}%</span></div>`).join("")}</div></div>`}
function val(e){let v=e.value;if(v==null)return '<span class="stats">unknown</span>';if(typeof v==="object")v=JSON.stringify(v);if(typeof v==="number"&&v>1e5)v=H(v);return esc(v)}
function panel(t){document.querySelectorAll(".ptabs button").forEach(b=>b.classList.toggle("on",b.dataset.t===t));const u=G.units[U],ru=R.units[U];let h="";
 if(t==="ov"){const nl=u.lanes.reduce((a,l)=>a+l.nodes.length,0);
  h+=`<h2>${esc(R.model)}</h2><div class="stats">${H(u.params)} params · ${u.lanes.length} components · ${nl} nodes · ${ru.n_tensors} tensors · ${esc(u.format)}</div>
  <div style="margin-top:6px"><span class="chip">rev ${esc((R.source.revision||"n/a").slice(0,12))}</span><span class="chip">headers + configs only</span>${R.trace?'<span class="chip">trace merged</span>':""}${u.variants.length?`<span class="chip">+${u.variants.length} identical variants</span>`:""}</div>
  <h3>Parameters by kind ${tag("HYPOTHESIS","leaf tensor name rules")}</h3><div class="card">${donut(u.kinds)}</div><h3>Layer stacks ${tag("OBSERVED","structure fingerprints")}</h3>`;
  u.lanes.forEach(l=>l.nodes.filter(n=>n.type==="block"&&n.params>.005*u.params).forEach(n=>{h+=`<div class="card"><div><code>${esc(n.path)}</code> ×${n.count} · ${H(n.params)}</div><div class="pat">${[...n.pattern].map(c=>`<i style="background:${TCOL[c.charCodeAt(0)-65]}" title="${c}"></i>`).join("")}</div>
   <div class="stats">${n.types.map((t,i)=>`<span style="color:${TCOL[i]}">■</span> ${t.type}: ${t.count}× ${esc(t.label)} (${H(t.params_each)})`).join("<br>")}</div></div>`}));
  h+=`<h3>Summary card</h3><table>${Object.entries(R.summary).map(([k,e])=>`<tr><th>${esc(k)}</th><td>${val(e)}${tag(e.evidence,e.why||e.source)}</td></tr>`).join("")}</table>`;
  if(ru.bridges.length)h+=`<h3>Candidate seams ${tag("HYPOTHESIS")}</h3>${ru.bridges.map(b=>`<div class="card"><code>${esc(b.value.tensor)}</code> ${esc(JSON.stringify(b.value.shape))}<div class="stats">in ≈ ${b.value.in_width_matches.map(esc).join(", ")}<br>out ≈ ${b.value.out_width_matches.map(esc).join(", ")}</div></div>`).join("")}`}
 if(t==="nd"){if(!sel){h="<p class='stats'>Click a node in the graph.</p>"}else{const n=sel;
  h+=`<h2><code>${esc(n.path)}</code></h2><div class="stats">${H(n.params)} params · ${esc(Object.keys(n.dtypes||{}).join(", "))}${n.executed!=null?` · ${n.executed?"executed":"not executed"} ${tag("MEASURED")}`:""}</div>`;
  const sm=(R.source_map||[]).filter(m=>m.path.endsWith(":"+n.path));if(sm.length&&sm[0].hits.length)h+=`<h3>Defined in source ${tag("SOURCE_VERIFIED",R.source_code&&R.source_code.repo)}</h3><div class="card mono">${sm[0].hits.map(esc).join("<br>")}</div>`;
  if(n.type==="block"){h+=`<h3>Repeated block ${tag("OBSERVED")}</h3><div class="pat">${[...n.pattern].map(c=>`<i style="background:${TCOL[c.charCodeAt(0)-65]}"></i>`).join("")}</div>`;
   n.types.forEach((t,i)=>{h+=`<div class="card"><b style="color:${TCOL[i]}">type ${t.type}</b> ×${t.count} · ${esc(t.label)} ${tag("HYPOTHESIS","leaf kinds")} · ${H(t.params_each)} each
    <table>${t.ops.map(o=>`<tr${sel._op===o.label?' style="outline:1px solid var(--sel)"':""}><td><span class="sw" style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${col(o.kind)}"></span> <code>${esc(o.label)}</code></td><td>${esc(o.kind)}</td><td class="n">${H(o.params)}</td><td class="mono">${o.tensors.map(x=>esc(x[0]+" "+JSON.stringify(x[1])+" "+x[2])).join("<br>")}</td></tr>`).join("")}</table></div>`})}
  else{h+=`<h3>Tensors ${tag("OBSERVED")}</h3><table>${(n.tensors||[]).map(x=>`<tr><td><code>${esc(x[0])}</code></td><td class="mono">${esc(JSON.stringify(x[1]))}</td><td>${esc(x[2])}</td></tr>`).join("")}</table>${n.n_tensors>(n.tensors||[]).length?`<p class="stats">${n.n_tensors} tensors in this subtree (direct ones shown).</p>`:""}`}
  if(R.trace){const m=R.trace.top.find(m=>m.module===n.path);if(m)h+=`<h3>Trace ${tag("MEASURED")}</h3><div class="card mono">${m.calls} calls · ${m.ms.toFixed(2)} ms<br>${esc(m.io)}</div>`}}}
 if(t==="tr"&&(R.trace||R.timeline)){const tr=R.trace;
  if(R.timeline&&R.timeline.events.length){const ev=R.timeline.events,lanes=[...new Set(ev.map(e=>e.lane))],T=Math.max(...ev.map(e=>e.t+(e.dur||0)),1),W=340,LH=24,P=70,kinds=[...new Set(ev.map(e=>e.kind))];
   let sv=`<svg viewBox="0 0 ${W+P+6} ${lanes.length*LH+24}" width="100%" style="font:10px ui-monospace,monospace">`;
   lanes.forEach((l,i)=>{sv+=`<text x="0" y="${i*LH+15}" fill="var(--mut)">${esc(l)}</text><line x1="${P}" x2="${W+P}" y1="${i*LH+LH/2}" y2="${i*LH+LH/2}" stroke="var(--line)"/>`});
   ev.forEach(e=>{const x=P+W*e.t/T,y=lanes.indexOf(e.lane)*LH+5,w=e.dur?Math.max(2,W*e.dur/T):3;sv+=`<rect x="${x}" y="${y}" width="${w}" height="${LH-10}" rx="2" fill="${TCOL[kinds.indexOf(e.kind)%TCOL.length]}"><title>${esc(JSON.stringify(e))}</title></rect>`});
   sv+=`<text x="${P}" y="${lanes.length*LH+18}" fill="var(--mut)">0</text><text x="${W+P}" y="${lanes.length*LH+18}" text-anchor="end" fill="var(--mut)">${T.toFixed(0)} ms</text></svg>`;
   h+=`<h3>Timeline ${tag("MEASURED")}</h3><div class="card">${sv}<div class="legend">${kinds.map((k,i)=>`<div><span class="sw" style="background:${TCOL[i%TCOL.length]}"></span>${esc(k)}</div>`).join("")}</div></div>`}
  if(tr){h+=`<h3>Execution ${tag("MEASURED")}</h3><div class="stats">${esc(tr.label)} · ${tr.executed_modules}/${tr.instantiated_modules} modules ran · ${tr.calls} calls · name mapping <code>${esc(tr.name_mapping)}</code></div>
   <table>${tr.top.slice(0,25).map(m=>`<tr><td><code>${esc(m.module)}</code><div class="stats mono">${esc(m.io)}</div></td><td class="n">${m.calls}×</td><td class="n">${m.ms.toFixed(1)} ms</td></tr>`).join("")}</table>
   ${tr.never_executed.length?`<h3>Never executed</h3><div class="card mono">${tr.never_executed.map(esc).join("<br>")}</div>`:""}
   <h3>Limits</h3><ul>${tr.limitations.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>`}}
 if(t==="cf"){h+=`<h3>Config facts ${tag("OBSERVED")}</h3><table>${R.config_facts.map(f=>`<tr><td><code>${esc(f.key)}</code><div class="stats">${esc(f.file)}</div></td><td class="mono">${esc(JSON.stringify(f.value)).slice(0,120)}</td></tr>`).join("")}</table>`;
  if(R.cross_checks.length)h+=`<h3>Config ↔ checkpoint</h3>${R.cross_checks.map(c=>`<div class="card mono">${esc(JSON.stringify(c.value))}</div>`).join("")}`;
  if(Object.keys(R.model_card).length)h+=`<h3>Model card ${tag("REPORTED")}</h3><table>${Object.entries(R.model_card).map(([k,e])=>`<tr><th>${esc(k)}</th><td>${val(e)}</td></tr>`).join("")}</table>`}
 if(t==="ab"){h+=`<h3>Evidence tags</h3><table><tr><td>${tag("OBSERVED")}</td><td>read from a checkpoint header / config / code at a pinned revision</td></tr><tr><td>${tag("REPORTED")}</td><td>stated by the authors (model card)</td></tr><tr><td>${tag("HYPOTHESIS")}</td><td>name or shape heuristic: roles, kinds, seams, in-column order</td></tr><tr><td>${tag("MEASURED")}</td><td>from a trace / timeline</td></tr><tr><td>${tag("UNKNOWN")}</td><td>not discoverable automatically</td></tr></table>
  <h3>Node colours</h3><div class="legend">${KINDS.map(k=>`<div><span class="sw" style="background:${col(k)}"></span>${k}</div>`).join("")}</div>
  <h3>Not observable statically</h3><ul>${R.not_observable_statically.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>
  ${R.skipped.length?`<h3>Not parsed</h3><ul>${R.skipped.map(s=>`<li><code>${esc(s.file)}</code>: ${esc(s.reason)}</li>`).join("")}</ul>`:""}
  <p class="stats">Generated by mynah-inspect, schema ${esc(R.schema_version)}. No weights were loaded and no model code was run.</p>`}
 $("#pb").innerHTML=h}
if(R.trace||R.timeline)$("#trtab").style.display="";draw(true);panel(location.hash.includes("trace")?"tr":"ov");addEventListener("resize",()=>fitView(layout()));
</script></body></html>
"""
