'use strict'
// 07§5：只显示公开摘录。配对方向来自逐种子报告，判定只使用已回传的结论。
const $ = id => document.getElementById(id)
const localCopy = !!$('embedded')
const pinnedStudy = document.currentScript.dataset.study
const shellId = document.currentScript.dataset.release
const pages = {home:'研究总览',routes:'研究路线',timeline:'实验时间线',decisions:'决策回放'}
const seeds = [17,29,43]
const repo = 'https://github.com/risogorrindo634-commits/panel-lab'
const safe = v => String(v).replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]))
const num = (v,n=6) => Number.isFinite(v) ? v.toFixed(n) : '—'
const idB = id => 'B'+String(id).padStart(2,'0')
const time = (t,n=8) => new Date((t+28800)*1000).toISOString().slice(11,11+n)
const stamp = s => new Date(Date.parse(s)+28800000).toISOString().slice(0,19).replace('T',' ')
const a = (route,txt,cl='') => `<a class="${cl}" href="#${safe(route)}">${safe(txt)}</a>`
const ext = (url,txt) => `<a href="${safe(url)}" target="_blank" rel="noopener noreferrer">${safe(txt)} ↗</a>`
const badge = (txt,cl='') => `<span class="badge ${cl}">${safe(txt)}</span>`
const arrow = '<span class="go" aria-hidden="true">↗</span>'
const code = s => `<code>${safe(s)}</code>`
const sub = s => `<p class="note">${s}</p>`
const chips = elems => `<div class="chips">${elems.join('')}</div>`
const details = (title,body,open=false) => `<details${open?' open':''}><summary>${safe(title)}</summary>${body}</details>`
const table = (labels,rows,cl='') => `<div class="scroll ${cl}"><table><thead><tr>${labels.map(t=>`<th scope="col">${safe(t)}</th>`).join('')}</tr></thead><tbody>${rows.map(cells=>`<tr>${cells.map(t=>`<td>${t}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
const intro = (k,t,txt='',side='') => `<div class="top"><div><div class="eyebrow">${safe(k)}</div><h1>${safe(t)}</h1>${txt?`<p>${txt}</p>`:''}</div>${side}</div>`
const tip = (title,msg) => `<div class="call"><b>${safe(title)}</b><p>${msg}</p></div>`
const pick = (id,label,items,key) => `<label class="select"><span>${safe(label)}</span><select id="${id}">${items.map(([k,v])=>`<option value="${safe(k)}"${String(k)===String(key)?' selected':''}>${safe(v)}</option>`).join('')}</select></label>`
const arm = k => a('model/'+k,k,'chip')
const batch = n => a('timeline/'+n,idB(n),'chip')
const question = (e,txt,cl='') => a('question/'+e.q+'/'+e.id,txt||e.a+' → '+e.b,cl)
const role = r => (r.backend==='cpu'?'强树':'单网')+(r.role==='predict'?'推理':r.backend==='cpu'?'选参':'训练')
const score = (r,metric) => r.exit?badge('退出 '+r.exit,'bad'):a('run/'+r.arm.toLowerCase()+'-'+r.seed,num(r[metric]),'score')
let study, statusInfo, pilotInfo, bridgeInfo, groupingInfo, revision, Q, A, B, R, E, selected='H07', windowKey='L', measure='auc', emphasis=-1
let lookup='', failedOnly=false, currentPath='', downloading=false
const scrollPositions = new Map()
const done = type => statusInfo.steps.filter(r=>!r.exit_code&&r.backend+'_'+r.role===type).length
function phase(){
 const f=statusInfo
 if(f.stop)return '执行停止，待核对'
 if(f.verified)return '开发反馈已核验'
 if(f.finish)return '回传待核验'
 if(f.queries||f.done===48)return '逐期评测 '+f.comparisons+' / 6'
 if(f.done>=30)return '独立推理 '+(done('npu_predict')+done('cpu_predict'))+' / 18'
 if(f.done>=24)return f.pending||f.done>24?'单网训练 '+done('npu_train')+' / 6':'选参结束，等待交接'
 return '强树选参 '+done('cpu_train')+' / 24'
}
function loadStudy(d){
 study=d;B=d.batches;A=d.models;R=d.runs
 Q=Object.fromEntries(d.groups.map(q=>[q.id,q]))
 E={}
 d.groups.forEach(q=>q.edges.forEach(e=>{e.q=q.id;E[e.id]=e}))
 for(const b of Object.values(B)){
   b.runs=b.arms.flatMap(k=>A[k].trials.map(name=>R[name])).sort((x,y)=>x.at-y.at)
   b.from=Math.min(...b.runs.map(r=>r.at))
   b.to=Math.max(...b.runs.map(r=>r.at+r.wall))
 }
}
// 首页是装饰性线稿，描绘听觉波形。真实数据图另外标出刻度、来源和种子。
function sound(){
 const lines=[]
 for(let i=0;i<53;i++){
   const u=i/52, points=[]
   for(let j=0;j<=195;j++){
     const x=j/195
     const peak=(c,w)=>Math.exp(-(((x-c)/w)**2))
     const y=133+(u-.5)*93*Math.sin(Math.PI*x)**1.35
       -41*peak(.206+.092*u,.087)+29*peak(.347+.066*u,.11)
       -(84-10*u)*peak(.572+.131*u,.11+.038*u)
       +43*peak(.73+.11*u,.085)-12*peak(.9+.025*u,.05)
       -12*Math.sin(6*x+u*5)*Math.sin(Math.PI*x)
     points.push((x*540).toFixed(1)+','+y.toFixed(1))
   }
   lines.push(`<polyline points="${points.join(' ')}" stroke="url(#copper)" stroke-width="${i%7===0?1.3:.8}" opacity="${(.65+.32*Math.cos(5*u)).toFixed(2)}"/>`)
 }
 return `<svg class="art" viewBox="0 0 540 240" aria-hidden="true" fill="none">
   <defs><linearGradient id="copper"><stop offset="0" stop-color="#d68b63" stop-opacity=".13"/><stop offset=".18" stop-color="#d37d51"/><stop offset=".66" stop-color="#b94c29"/><stop offset=".9" stop-color="#c76f45"/><stop offset="1" stop-color="#d68b63" stop-opacity=".1"/></linearGradient></defs>
   <g stroke="#cdbdaa" stroke-width=".8" stroke-dasharray="2 5"><path d="M88 38v157M300 9v209M443 26v194M30 133h481"/></g>${lines.join('')}
   <path stroke="#b7512d" stroke-width="1.35" d="M84 38h8m-4-4v8M439 26h8m-4-4v8M296 218h8m-4-4v8"/></svg>`
}
function facts(rows){
 return `<div class="stats">${rows.map(([n,title,url])=>`<a href="#${url}"><strong>${n}</strong><span>${safe(title)}</span></a>`).join('')}</div>`
}
function home(){
 const trials=Object.values(R), ok=trials.filter(r=>!r.exit).length
 return `<section class="hero"><div class="lede">
 <div class="eyebrow"><i></i> RSI / 用户行为预测</div>
 <h1>用户会减少收听吗<span>？</span></h1>
 <p>从过去的收听行为预测未来四周合格播放次数是否下降过半。我们在 Yambda 5B 上检验纯神经网络能否在每个时期都领先两种强树对照 <b>超过 0.200 AUC</b>。</p>
 </div>${sound()}</section>
 ${directionsHome()}
 <div class="explore-heading"><span>Yambda · 训练探索</span><span>以下仅统计训练内留出的实验</span></div>
 ${facts([[study.groups.length,'研究问题','home/list'],[Object.keys(B).length,'实验批次','timeline'],[Object.keys(A).length,'网络配置','models'],[Object.keys(E).length,'配方对照','lineage'],[ok+'<em> / '+trials.length+'</em>','训练成功','models'],[trials.length-ok,'技术退出','models/failed']])}
 <section id="grid" class="grid">
 <div><div class="linehead"><h2>训练探索的 ${study.groups.length} 个问题</h2>${a('method','如何读这份记录 ↗','minor')}</div>
 <div class="topics" aria-label="选择研究问题">${study.groups.map(q=>`<button type="button" data-topic="${q.id}" aria-pressed="${selected===q.id}">
 <span class="id">${q.id}</span><b>${safe(q.short)}</b>${badge(q.status,q.style)}<span class="chev" aria-hidden="true">›</span></button>`).join('')}</div>
 ${sub('问题按原计划事后归类。不同问题可以复用同一对照。')}
 </div><div id="focus" class="focus" aria-live="polite">${feature(Q[selected])}</div></section>
 <section class="readmore"><h2>沿着证据回看</h2><div class="reads">
 ${[['18','一轮和两轮，是两条并行的假设','L2 尚未结清，L3 就已按原计划登记。'],['20','AUC 上升，为什么仍保留简单方案？','逐个种子核对 AP，回看事前的取舍标准。'],['13','加宽没有奏效，反例来自哪里？','两种读序下检验容量假设，保留不同意见。']].map(([id,title,text])=>`<a href="#decisions/${id}"><span class="id">B${id} ${arrow}</span><h3>${title}</h3><p>${text}</p></a>`).join('')}
 </div></section>`
}
function blip(t){
 return t===undefined?'<span class="na" aria-label="缺失">缺</span>':`<span class="mark ${t==='↑'?'up':t==='↓'?'down':'same'}" aria-label="${t==='↑'?'提高':t==='↓'?'降低':'一致'}">${t}</span>`
}
function directions(e,metric){
 return '<span class="marks">'+e.pairs.map(p=>blip(p[metric])).join('')+'</span>'
}
function feature(q){
 const matched=q.edges.reduce((n,e)=>n+e.pairs.filter(p=>!p.missing).length,0)
 const block=q.id==='H07'?plot():table(['对照 → 实验','AUC','AP','计划'],q.edges.slice(0,4).map(e=>[question(e),directions(e,'auc'),directions(e,'ap'),batch(e.source)]),'summary-table')+
 sub('每列依次为种子 17、29、43。↑ 提高，↓ 降低，= 一致。'+(q.edges.length>4?' 此处列出前四项。':''))
 return `<div class="linehead"><span class="eyebrow">${q.id} &nbsp; / &nbsp; 训练内留出</span>${badge(q.status,q.style)}</div>
 <h2>${safe(q.title)}</h2><p class="finding">${safe(q.finding)}</p>${block}
 <div class="rule"></div>
 <div class="summary-bottom"><div><div class="kicker">当前取舍</div><p>${safe(q.action)}</p></div>
 ${a('question/'+q.id,'查看 '+q.edges.length+' 项对照 →','primary')}</div>
 ${sub(`同种子配齐 ${matched} / ${3*q.edges.length} 对。结论只用于开发选路。`)}`
}


// 数据图只使用报告中的单次验证指标。折线连接同一网络和种子，不汇总不同人群。
function plot(){
 const ks=[1,2,3].map(i=>windowKey+i)
 const rows=seeds.map((seed,i)=>ks.map(k=>R[A[k].trials[i]]))
 const vals=rows.flat().map(r=>r[measure])
 const step=.0002
 const low=Math.floor((Math.min(...vals)-.00005)/step)*step
 const high=Math.ceil((Math.max(...vals)+.00005)/step)*step
 const x=i=>85+181*i, y=v=>17+158*(high-v)/(high-low)
 const divisors=(high-low)/step>6?2:1
 const grid=[]
 for(let v=low;v<high+.00001;v+=step*divisors){
   grid.push(`<path d="M72 ${y(v)} H468" class="guide"/><text x="60" y="${y(v)+5}" text-anchor="end">${num(v,4)}</text>`)
 }
 const stages=['46.6 万','一轮','两轮']
 const title=measure.toUpperCase()
 const guide=stages.map((v,i)=>`<text x="${x(i)}" y="204" text-anchor="middle">${v}</text>`).join('')
 const curves=[0,1,2].sort((a,b)=>(a===emphasis)-(b===emphasis)).map(i=>{
   const rr=rows[i]
   const d=rr.map((r,j)=>x(j)+','+y(r[measure])).join(' ')
   const dots=rr.map((r,j)=>{
     const name=A[ks[j]].trials[i], info=`${ks[j]} · 种子 ${r.seed} · ${title} ${num(r[measure])}`
     const shape=['<circle r="5"/>','<rect x="-4.6" y="-4.6" width="9.2" height="9.2" rx="1"/>','<path d="M0 -6.2 6 5 -6 5Z"/>'][i]
     return `<a href="#run/${name}" transform="translate(${x(j)} ${y(r[measure])})" aria-label="${info}" data-info="${info}"><circle class="hit" r="10"/>${shape}<title>${info}</title></a>`
   }).join('')
   return `<g class="seed s${i}${emphasis>=0&&emphasis!==i?' dim':''}"><polyline points="${d}"/>${dots}</g>`
 }).join('')
 return `<div class="plot"><div class="linehead"><div class="split">${['L','S'].map((k,i)=>`<button type="button" data-window="${k}" aria-pressed="${k===windowKey}">${i?'五窗 · W19':'三窗 · W15'}</button>`).join('')}</div>
 <div class="split">${['auc','ap'].map(k=>`<button type="button" data-measure="${k}" aria-pressed="${k===measure}">${k.toUpperCase()}</button>`).join('')}</div></div>
 <svg viewBox="0 0 495 218" role="group" aria-label="EMA 时间常数与训练内留出 ${title}">${grid.join('')}${guide}${curves}</svg>
 <div class="legend">${seeds.map((s,i)=>`<button type="button" data-seed="${i}" class="s${i}" aria-pressed="${i===emphasis}"><i>${['●','■','▲'][i]}</i> 种子 ${s}</button>`).join('')}</div>
 <div class="readout" id="readout" aria-live="polite">EMA 时间常数按有效样本计。点选种子突出曲线，点选数据点查看原值。</div>
 ${details('查看九个数据点',table(['种子',...stages],rows.map((rr,i)=>[seeds[i],...rr.map(r=>score(r,measure))]),'plot-data'))}
 </div>`
}
function comparisons(edges,active){
 return table(['对照 → 实验','分支','AUC','AP','计划'],edges.map(e=>[
   question(e,null,e.id===active?'chosen':''),safe(e.label)+(e.origin==='回顾补充'?'　'+badge('补充','warn'):''),
   directions(e,'auc'),directions(e,'ap'),a('decisions/'+e.source,idB(e.source))
 ]),'contrast')
}
function detail(q,choice){
 const e=q.edges.find(v=>v.id===choice)||q.edges[0]
 const from=A[e.a],to=A[e.b],plan=B[e.source]
 const rows=e.pairs.map((p,i)=>{
   const left=R[from.trials[i]],right=R[to.trials[i]]
   return [p.seed,score(left,'auc'),score(right,'auc'),blip(p.auc),score(left,'ap'),score(right,'ap'),blip(p.ap)]
 })
 return `<div class="crumb">${a('routes','← 研究路线')}<span>/</span>${a('home/'+q.id,'Yambda 训练探索')}<span>/</span>${q.id}</div>
 ${intro(q.id+'   /   '+q.short,q.title,safe(q.expect),badge(q.status,q.style))}
 <div class="twos"><section class="tint"><h3>结论与选择</h3><p>${safe(q.finding)}</p><b>${safe(q.action)}</b></section>
 <section><h3>证据限制</h3><p>${safe(q.limit)}</p><h3>什么会改变判断</h3><p>${safe(q.next)}</p></section></div>
 <div class="section-title"><h2>逐种子对照</h2>${pick('compare','切换分支',q.edges.map(z=>[z.id,z.a+' → '+z.b+'　'+z.label]),e.id)}</div>
 <article class="paper">
  <div class="linehead"><h2>${arm(e.a)} <span class="thin">→</span> ${arm(e.b)}　${safe(e.label)}</h2>
  ${chips([badge('第 '+from.ends.at(-1)+' 周留出'),badge(e.kind),badge(e.origin,e.origin==='回顾补充'?'warn':'')])}</div>
  ${table(['种子',e.a+' AUC',e.b+' AUC','趋势',e.a+' AP',e.b+' AP','趋势'],rows,'paired')}
  ${sub('箭头按未舍入值标出。点击分数核对该次训练。退出项没有指标，不按零计。')}
  <div class="diff"><div><h3>实际变化的字段</h3>
    ${table(['字段',e.a,e.b],e.edits.map(cells=>cells.map(code)),'fields')}</div>
  <div><h3>这项比较从何而来</h3>
  <p>${safe(plan.explanation)}</p><div class="links">${a('decisions/'+e.source,'回放 '+idB(e.source)+' 的决定 →')}${a('timeline/'+e.source,'看执行时间 →')}</div></div></div>
  ${details('读取顺序、权重与运行时长',table(['种子','读序摘要','权重摘要',e.a+' 秒',e.b+' 秒'],e.pairs.map((p,i)=>[
    p.seed,p.missing?'未配齐':p.order?'一致':'改变',p.missing?'未配齐':p.weights?'一致':'不同',num(R[from.trials[i]].wall,1),num(R[to.trials[i]].wall,1)
  ])))}
 </article>
 <div class="section-title"><h2>全部 ${q.edges.length} 项分支对照</h2>${a('models','配置索引 ↗')}</div>
 ${sub('每列按种子 17、29、43 排列。对照箭头不代表训练顺序或权重继承。选择左侧配对查看详情。')}
 ${comparisons(q.edges,e.id)}`
}
function modelTable(){
 const rows=Object.entries(A).filter(([k,v])=>{
   const text=[k,v.name,v.setting,...v.trials].join(' ').toLowerCase()
   return text.includes(lookup.trim().toLowerCase())&&(!failedOnly||v.trials.some(t=>R[t].exit))
 })
 if(!rows.length)return '<p class="empty">没有符合的配置。</p>'
 return table(['配置','网络与训练方案','批次','种子 17','种子 29','种子 43'],rows.map(([k,v])=>[
   arm(k),safe(v.name+' · '+v.setting),batch(v.batch),...v.trials.map(n=>R[n].exit?a('run/'+n,'退出 '+R[n].exit,'negative'):score(R[n],'auc'))
 ]),'models')
}
function modelIndex(){
 return intro('Yambda 5B   /   开发留出','配置与训练记录','每行列出三个种子的末轮验证 AUC。不同时间窗的数值不宜直接比较。')+
 `<div class="tools"><input id="query" type="search" placeholder="按配置、名称或种子检索" aria-label="检索配置" value="${safe(lookup)}">
 <label><input id="errors" type="checkbox" ${failedOnly?'checked':''}> 仅有技术失败的配置</label></div>
 <div id="matches">${modelTable()}</div>`
}
function record(k,t){
 const cfg=A[k], ids=cfg.trials, refs=Object.values(E).filter(e=>[e.a,e.b].includes(k))
 const row=t?R[t]:null
 const rows=ids.map(n=>{
   const r=R[n]
   return [a('run/'+n,n,n===t?'chosen':''),r.seed,r.exit?badge('退出 '+r.exit,'bad'):badge('完成','good'),score(r,'auc'),score(r,'ap'),num(r.wall,1),num(r.cost)]
 })
 const back=t?a('model/'+k,'← 配置 '+k):a('models','← 配置索引')
 return `<div class="crumb">${back}${a('decisions/'+cfg.batch,'计划 '+idB(cfg.batch))}</div>
 ${intro('W'+cfg.ends.at(-1)+'   /   训练内留出',t?'单次训练 · '+t:'配置 '+k,safe(cfg.name+' · '+cfg.setting)+'。共 '+cfg.ends.length+' 个训练窗，固定 '+cfg.train.epochs+' 轮。')}
 ${row?tip(row.exit?'技术失败 · 退出 '+row.exit:'核对训练报告原值',
   (row.exit?'退出原因尚未确认，费用已记入。':`AUC ${code(row.auc)}　AP ${code(row.ap)}`)+
   `<br>训练时间 ${time(row.at)}–${time(row.at+row.wall)}　回执摘要 ${code(row.ref)}`):''}
 ${table(['训练','种子','状态','末轮 AUC','末轮 AP','耗时 / 秒','卡时'],rows)}
 ${sub('三份独立训练，仅列单网成绩。回执和配方仅展示摘要前十六位，供源端对账。')}
 ${details('模型与训练配方 · '+cfg.recipeRef,`<pre>${safe(JSON.stringify({model:cfg.model,train:cfg.train},null,2))}</pre>`)}
 <div class="section-title"><h2>哪些结论依赖这项配置？</h2></div>
 ${study.groups.filter(q=>refs.some(e=>q.id===e.q)).map(q=>`<div class="pair-row">${a('question/'+q.id,q.id+' · '+q.short)}
 ${chips(refs.filter(e=>e.q===q.id).map(e=>question(e,null,'chip')))}</div>`).join('')}`
}

const switchTime=active=>`<div class="cases">${a('timeline','按实验批次',active?'chip':'chip chosen')}${a('lineage','按研究问题',active?'chip chosen':'chip')}</div>`
function axis(t,y){
 return [0,.5,1,8,8.5,9,9.5,10,10.5,11].map(h=>{
   const xx=xTime(t+h*3600)
   const anchor=h===1?'end':h===8?'start':'middle'
   return `<path d="M${xx} 37V${y}" class="guide"/><text class="axis" text-anchor="${anchor}" x="${xx}" y="22">${time(t+h*3600,5)}</text>`
 }).join('')+'<text x="484" y="22" text-anchor="middle" class="axis">//</text>'
}
const dayStart=Date.UTC(2026,11,18,16)/1000
const xTime=t=>{const h=(t-dayStart)/3600;return 258+206*(h>7?h-7:h)+(h>7?42:0)}
// 同一配置会回答多个问题。只画此次比较中新列入的配置，先合并真实的并发区间，不重复记账。
function lineage(){
 const h=54, end=42+h*study.groups.length
 const times=study.groups.map((q,i)=>{
   const ids=new Set(q.edges.flatMap(e=>[e.a,e.b].filter(k=>A[k].batch===e.source)))
   const runs=[...ids].flatMap(k=>A[k].trials.map(n=>R[n])).sort((a,b)=>a.at-b.at)
   const intervals=[]
   for(const r of runs){
     const prev=intervals.at(-1)
     if(!prev||prev[1]<r.at)intervals.push([r.at,r.at+r.wall])
     else prev[1]=Math.max(prev[1],r.at+r.wall)
   }
   const y=42+h*i
   const spans=intervals.map(([l,r])=>`<rect rx="5" x="${xTime(l)}" y="${y+21}" width="${xTime(r)-xTime(l)}" height="11">
    <title>${time(l)}–${time(r)}</title></rect>`).join('')
   return `<a href="#lineage/${q.id}" aria-label="${q.id} ${safe(q.short)}">
    <rect class="row-bg" x="1" y="${y+1}" width="1140" height="${h-2}" rx="6"/>
    <text x="10" y="${y+31}" class="tid">${q.id}</text><text x="58" y="${y+31}">${safe(q.short)}</text>
    <g class="activity">${spans}</g></a>`
 })
 return intro('Yambda 5B   /   12 月 19 日 · 北京时间','哪些假设在并行探索？','每个时间段表示至少一个与该问题相关的新配置在训练。一个实验可能回答多个问题。')+
 switchTime(true)+`<article class="paper"><h2>研究问题与真实运行区间</h2>
 ${sub('按每项对照中新登记的配置合并重叠时间。包含技术失败。空档 01:00 至 08:00 已折叠。点击一行查看分支。')}
 <div class="scroll"><svg viewBox="0 0 1156 ${end}" class="timeline" role="group" aria-label="开发研究按问题的运行区间">
 <text x="10" y="22" class="axis">问题　　研究内容</text>${axis(dayStart,end)}${times.join('')}</svg></div></article>
 <div class="section-title"><h2>从问题追到原计划</h2></div>
 ${sub('左侧是同条件或注明差异的实验对照。右侧是登记它的计划。点击批次可还原当时已知的证据。')}
 ${study.groups.map(q=>{
    const batches=[...new Set(q.edges.map(e=>e.source))].sort((a,b)=>a-b)
    return `<section id="line-${q.id}" class="line-block"><div class="linehead"><h3>${a('question/'+q.id,q.id+' · '+q.short)}</h3>${badge(q.status,q.style)}</div>
      <p>${safe(q.action)}</p>
      ${batches.map(n=>`<div class="pair-row">${chips(q.edges.filter(e=>e.source===n).map(e=>question(e,e.a+' → '+e.b+(e.origin==='回顾补充'?' · 补充':''),'chip')))}
      ${a('decisions/'+n,idB(n)+' · '+B[n].title+' ↗')}</div>`).join('')}</section>`
 }).join('')}`
}

const range = b => time(b.from)+'–'+time(b.to)
const associated = id => Object.values(E).filter(e=>e.source===id)
const ordered = () => Object.values(B).sort((x,y)=>x.from-y.from)
const branchPicker = (kind,id,all=false) => pick(kind,'批次',[...(all?[['all','全部批次']]:[]),...Object.values(B).map(b=>[b.id,idB(b.id)+'　'+B[b.id].title])],id)
function timeline(id){
 const b=B[id]
 let y=39
 const x=xTime
 const slots=ordered().map(v=>{
   const tracks=[]
   const strips=v.runs.map(t=>{
     let n=tracks.findIndex(end=>end<=t.at)
     if(n<0)n=tracks.length
     tracks[n]=t.at+t.wall
     const w=x(t.at+t.wall)-x(t.at)
     return `<rect class="${t.exit?'failed':'strip'}" rx="1.5" x="${x(t.at)}" y="${n*5}" width="${w}" height="4"/>`
   }).join('')
   const h=Math.max(38,tracks.length*5+13),mid=y+h/2
   const row=`<a href="#timeline/${v.id}" aria-label="${idB(v.id)} ${safe(v.title)}，${range(v)}" class="${b&&b.id===v.id?'current':''}">
   <rect class="row-bg" x="1" y="${y+1}" width="1142" height="${h-2}" rx="7"/>
   <text x="10" y="${mid+5}" class="tid">${idB(v.id)}</text>
   <text x="58" y="${mid+5}">${safe(v.title)}</text>
   <g transform="translate(0 ${mid-tracks.length*2.5})">${strips}</g>
   <title>${idB(v.id)} · ${range(v)} · ${v.runs.length} 次训练</title></a>`
   y+=h
   return row
 })
 const ticks=axis(dayStart,y)
 return intro('Yambda 5B   /   12 月 19 日 · 北京时间','哪些实验同时在跑？','每段是一项训练的实际起止时间。按首项开跑时间排序，批号沿用计划登记顺序。',branchPicker('timeline-pick',b?b.id:'all',true))+
 switchTime(false)+(b?batchDetail(b):'')+
 `<section class="paper"><div class="linehead"><h2>开发训练时间线</h2><div class="legend"><span class="s1"><i>━</i> 成功</span><span class="s0"><i>━</i> 退出</span></div></div>
 ${sub('01:00 至 08:00 没有开发训练，图中折叠这段空档。点击一行查看逐项训练与并行批次。')}
 <div class="scroll"><svg class="timeline" viewBox="0 0 1156 ${y+2}" role="group" aria-label="各批训练的实际起止时间">
 <text class="axis" x="10" y="22">批次　　研究内容</text>${ticks}${slots.join('')}</svg></div></section>
 <div class="section-title"><h2>逐批索引</h2>${a('decisions','按计划登记顺序回放 →')}</div>
 ${table(['批次','问题','运行时段','成功 / 尝试','重叠批次'],ordered().map(t=>[batch(t.id),a('timeline/'+t.id,t.title),code(range(t)),
 t.runs.filter(r=>!r.exit).length+' / '+t.runs.length,t.concurrent.map(i=>a('timeline/'+i,idB(i))).join(' ')||'无']))}`
}
function batchDetail(b){
 return `<article class="paper"><div class="linehead"><h2>${idB(b.id)} · ${safe(b.title)}</h2>${a('decisions/'+b.id,'当时为什么选它？ →')}</div>
 <p>${safe(b.reading)}</p>
 <div class="pair-row"><span>与本批有重叠</span>${b.concurrent.length?chips(b.concurrent.map(batch)):'无'}</div>
 ${details('展开 '+b.runs.length+' 次训练 · '+range(b),table(['训练记录','开始','结束','验证 AUC','验证 AP','退出'],b.runs.map(t=>[
 a('run/'+t.arm.toLowerCase()+'-'+t.seed,t.arm+' · '+t.seed),time(t.at),time(t.at+t.wall),score(t,'auc'),score(t,'ap'),t.exit||'成功'
 ])))} </article>`
}
function decisions(n){
 const b=B[n]
 const inputs=b.inputs.map(i=>question(E[i.edge],null,'chip'))
 const forward=Object.values(B).filter(v=>v.inputs.some(i=>E[i.edge].source===b.id))
 const past=b.priorSuccess?new Set(b.priorSuccess):null
 const before=past?details('核对当时已返回的每个种子',sub('仅列事前已结算的回执，数值依次是 AUC、AP。打开单次训练会进入最终记录。')+
 table(['配置','种子 17','种子 29','种子 43'],Object.keys(A).filter(k=>A[k].batch<n).sort().map(k=>[
 code(k),...A[k].trials.map(name=>{
   const t=R[name]
   if(b.priorError.includes(name))return a('run/'+name,'退出 '+t.exit,'negative')
   return past.has(name)?a('run/'+name,num(t.auc)+' / '+num(t.ap),'score'):'未结算'
 })]),'prior')):''
 const previous=n>1?a('decisions/'+(n-1),'← '+idB(n-1)):''
 const next=B[n+1]?a('decisions/'+(n+1),idB(n+1)+' →'):''
 return intro('研究手记  /  计划登记顺序','决策回放','先看立项时能用的证据。展开最后一节，再看结果和取舍。',branchPicker('decide-pick',n))+
 `<div class="cases">${[[7,'引用反馈'],[8,'标准含糊'],[13,'证据未齐'],[18,'并行设计'],[20,'保留简单方案']].map(([k,v])=>a('decisions/'+k,idB(k)+' · '+v,n===k?'chip chosen':'chip')).join('')}</div>
 <article class="paper review">
 <div class="linehead"><div class="eyebrow">${idB(n)} &nbsp; / &nbsp; ${safe(b.kind)}</div><div class="links">${previous}${next}</div></div>
 <h2>${safe(b.title)}</h2>
 <div class="twos"><section><h3>原计划摘录</h3>
 <blockquote>${safe(b.objective)}</blockquote>
 <ul>${b.design.map(v=>`<li>${safe(v)}</li>`).join('')}</ul>${sub('计划摘要 '+code(b.planRef))}</section>
 <section><h3>立项时可用的证据</h3>
 <p>${past?`此前 ${b.priorN} 次计划中，${past.size} 次成功，${b.priorError.length} 次技术退出，还有 ${b.priorN-b.settled} 次未结算。`:'没有逐项事前快照，未用最终结果补写。'}</p>
 ${b.context.length?chips(b.context.map(c=>badge(c.arm+'　'+c.ok+'/3',c.ok===3?'good':'')))+sub('与问题相关的早期配置及成功份数。可用的结果不一定用于做决定。'):''}
 ${inputs.length?'<h3>计划明确引用的对照</h3>'+chips(inputs):''}
 ${tip('回顾说明',safe(b.explanation))}</section></div>
 ${before}
 <details id="later"><summary>揭开结果与取舍</summary>
 <p class="finding">${safe(b.reading)}</p>
 ${comparisons(associated(n))}
 ${sub('AUC、AP 均按种子 17、29、43 排列。配对方向与训练次序分别记录。')}
 ${forward.length?'<p>后续明确引用此处证据　'+forward.map(v=>a('decisions/'+v.id,idB(v.id)+' '+v.title)).join('　')+'</p>':''}
 ${a('timeline/'+n,'查看实际运行时间与并行批次 →')}</details></article>
 ${sub('原计划保留研究部分。标题、分组、回顾说明和取舍为事后整理的研究草稿。完整三种子已结算且计划原文明示影响选择，才标“明确引用”。')}`
}
// 先按研究问题组织，再注明证据适用的阶段。独立冻结的对照与训练内探索并行，不能画成晋级关系。
// 07§5.4。两条路线分别读取快照。首轮记录只说明首轮，不从计划推断排队或已启动。
const pilotReview='e604022be99cbb015b377496d008534e6053049a50089cc315e5477ca4d760af'
let reviewMatches=false
async function matchesReview(pilot){
 if(!pilot?.verified||pilot.stop||!pilot.rows.every(r=>r.state==='settled'))return false
 // 研究回顾引用已发表的三种子均值。即使任务图相同，报告或分数更换也不沿用。
 return await checksum(JSON.stringify(pilot.rows.map(r=>[r.arm,r.seed,r.receipt,r.val_auc,r.val_ap])))===pilotReview
}
const routeClock=info=>stamp(info.date).slice(5,16)
const overdue=info=>!info.verified&&!info.stop&&!info.finish&&Date.now()-Date.parse(info.date)>7200000
function progressLine(label,n,total){
 return `<div class="count-line"><span>${safe(label)}</span><strong>${n} / ${total}</strong>
 <progress aria-label="${safe(label)}" max="${total}" value="${n}"></progress></div>`
}
function roundNote(s){
 if(!s.verified||s.stop)return s.stop?'有执行异常，保留现有记录，待核对。':'逐期比较回传核验后再显示结论。'
 const rows=s.evidence.filter(r=>r.factor==='frozen').sort((a,b)=>a.week-b.week)
 return '相对冻结强树，'+rows.map(r=>'第 '+safe(r.week)+' 周 ΔAUC '+signed(r.mean_d_auc)).join('，')+'。'
}
function roundNext(s){
 if(!s.verified||s.stop)return a('timeline/round','查看已结算任务 →')
 const route=s.evidence.filter(r=>r.factor==='moe')
 const order=route.length===2&&route.every(r=>r.verdict==='通过')?'专家路由':'共享头'
 return '本轮无需恢复。'+a('decisions/round','按原计划先比较'+order+'下的任务数 →')
}
function pilotNote(){
 if(!pilotInfo)return '暂无五窗训练快照，可回看合成对照。'
 if(pilotInfo.stop)return '执行已停，待核对失败记录。'
 if(!pilotInfo.verified)return '五窗训练仅用训练内留出，整批核验后再展示成绩。'
 if(!reviewMatches)return '首轮已核验。训练内留出结果不能判定对强树的优势。'
 return '留出 AUC 从原模型的 0.732740 提高到组均值的 0.735887，仍低于单网 J 的 0.738185。'
}
function pilotNext(){
 if(currentRound())return a('pwm/'+currentRound().key,roundName(currentRound())+' →')
 if(groupingInfo)return a('pwm/grouping','跟进第三轮的字段分组对照 →')
 if(bridgeInfo)return a('pwm/bridge','跟进第二轮的组均值与跨周传递 →')
 if(!pilotInfo)return a('pwm/bundle','查看合成验证 →')
 if(!pilotInfo.verified||pilotInfo.stop)return a('timeline/pilot','查看逐次记录 →')
 return a('pwm/bridge','第二轮拟训练 27 次，尚无真实训练回传 →')
}
function routeProgress(pwm){
 if(pwm&&currentRound())return followProgress(currentRound())
 if(pwm&&groupingInfo)return groupingProgress()
 if(pwm&&bridgeInfo)return bridgeProgress()
 return firstProgress(pwm)
}
function firstProgress(pwm){
 const info=pwm?pilotInfo:statusInfo
 if(!info)return `<div class="route-progress">${sub(pilotNote())}${pilotNext()}</div>`
 const n=pwm?info.rows.filter(r=>r.state==='settled').length:info.done
 const label=pwm?'首轮五窗训练':'跨期验证执行'
 const state=info.stop?'已停止 · 待核对':info.verified?'本轮已完成':overdue(info)?'快照超过 2 小时':pwm?pilotStatus():phase()
 const extra=pwm?'测试查询 '+info.queries+' 次':'逐期比较 '+info.comparisons+' / 6'
 return `<div class="route-progress" data-series="${pwm?'pilot':'round'}">
 <div class="route-meta">${badge(state,info.stop?'bad':info.verified?'good':'warn')}<span>${extra}</span>
 <time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine(label,n,pwm?21:48)}
 <p>${pwm?pilotNote():roundNote(info)}</p>
 <p class="route-next">${pwm?pilotNext():roundNext(info)}</p></div>`
}
function directionsHome(){
 return `<section class="route-summary" aria-label="并行研究路线">
 <div class="linehead"><h2>研究进度</h2>${a('routes','查看全部分支 →')}</div>
 <div class="path-grid">${[false,true].map(pwm=>`<article class="route-brief">
 <h3><a href="#${pwm?(currentRound()?'pwm/'+currentRound().key:groupingInfo?'pwm/grouping':bridgeInfo?'pwm/bridge':'pwm'):'round'}"><span class="path-id">${pwm?'02':'01'}</span>
 ${pwm?'用户状态演化模型':'Yambda 单网与强树'}${arrow}</a></h3>
 ${routeProgress(pwm)}</article>`).join('')}</div>${agendaLink()}</section>`
}
// 07 §5.4。研究说明来自代码中已核对的清单，服务快照只能提供任务状态与完整的整批回传。
const plans=[{"contrasts":[["D4","A4"],["D1","A1"],["D4","D1"],["A4","A1"],["D4","A4","D1","A1"],["Q4","D4"],["D4","N"],["A4","N"],["D4","J"],["D4","E"]],"criteria":[["变化量","两段均有观测时，D4 与 A4 能线性互换。只有 D4 对 A4 的三对种子、两项指标全部提高，才支持显式差分这种表示。"],["时间尺度","同时观察 D4 对 D1 和两组差分的交互差。两项与 D4 对 A4 均一致提高，才支持继续研究四周特有效应。"],["成本与参照","D4 和 A4 各增加 11,072 个参数。若两者都不能稳定超过 N，停止扩大类似窗口。D4 若对 J 全部落后，也停止追加 D4。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量对照",104577],["pwm_delta4","D4","两段四周 · 近期水平与差值",115769],["pwm_mean","N","上一轮保留的语义十组",104697],["pwm_level4","A4","两段四周 · 分别输入水平",115769],["pwm_relative4","Q4","两段四周 · 近期水平与有界差",115769],["pwm_delta1","D1","相邻两周 · 近期水平与差值",115769],["pwm_level1","A1","相邻两周 · 分别输入水平",115769]],"key":"windows","prior":"第三轮语义十组比单组的 AUC 高 0.001811，三个种子的 AP 也全部提高。改为均衡分组未超过语义分组，且相对 J 六项全负。保留语义组 N，检验能否通过近期行为变化缩小它与主网 E 的 0.002360 差距。","question":"显式差分能改善收听量下降预测吗？","release":"024763b9679b7bcd953ef3cbe7fce827e4d94e67","steps":31040,"study":"a84d4fdf3bd5fd2ab0685840b406ba525eb019ad1677ecb7f773cf09d0072455","summary":"固定字段分组，只使用相同的 12 周历史。把相邻两段的水平、差值和有界差分开比较，再看一周与四周是否不同。","title":"近期水平与变化","topic":1}]
let followups=[]
const currentRound=()=>followups.at(-1)
const lookupRound=key=>followups.find(t=>t.key===key)
const roundPath=path=>['pwm','timeline','decisions'].includes(path.split('/')[0])&&lookupRound(path.split('/')[1])
function checkFollowups(raw,first,second,third){
 if(!Array.isArray(raw)||raw.length>plans.length||raw.length<followups.length)throw Error('后续轮次不连续')
 const earlier=[...(first?.rows??[]),...(second?.rows??[])]
 let parent=third
 return raw.map((info,i)=>{
   const spec=plans[i], number='第'+(i+4)+'轮'
   if(!info)throw Error(number+'缺少记录')
   checkTraining(info,parent,followups[i]?.info,spec.study,spec.design,number,earlier)
   if(info.verified&&info.rows.some((r,j)=>r.expected_steps!==spec.steps||r.parameters!==spec.design[Math.floor(j/seeds.length)][3]))throw Error(number+'与预登记规格不符')
   earlier.push(...parent.rows)
   parent=info
   return {...spec,info,number,previous:i?plans[i-1].key:'grouping'}
 })
}
function roundState(r){
 if(r.info.stop)return '已停止 · 待核对'
 if(r.info.verified)return '整轮已核验'
 if(overdue(r.info))return '快照超过 2 小时'
 if(r.info.rows.every(x=>x.state==='settled'))return '结算完毕 · 待核验'
 return r.info.rows.some(x=>x.state==='started')?'训练中':'等待派发'
}
const roundBadge=r=>badge(roundState(r),r.info.stop?'bad':r.info.verified?'good':'warn')
const roundName=r=>r.number+' · '+r.title
const roundLinks=r=>a('pwm/'+r.key,roundName(r))+a('timeline/'+r.key,'逐项进度')+a('decisions/'+r.key,'决策回放')
function followProgress(r){
 const info=r.info
 return `<div class="route-progress" data-series="${r.key}">
 <div class="route-meta">${roundBadge(r)}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine(r.number+'已结算',info.rows.filter(x=>x.state==='settled').length,info.rows.length)}
 <p>${safe(r.question)}${info.verified?'仅作训练内选优。':'整轮核验后显示配对差值。'}</p>
 <p class="route-next">${a('pwm/'+r.key,'查看'+r.title+' →')}</p></div>`
}
function comparisonRows(r){
 if(!r.info.verified)return ''
 const byLabel=Object.fromEntries(r.design.map(([arm,k])=>[k,r.info.rows.filter(x=>x.arm===arm)]))
 const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
 // 成对相减，只整理原报告末轮标量。每个种子的预测和测试标签均不出现在网页。
 const delta=(a,b,k,i)=>byLabel[a][i][k]-byLabel[b][i][k]
 const pairs=r.contrasts.flatMap(([a,b,c,d])=>{
   const values=['val_auc','val_ap'].map(k=>seeds.map((_,i)=>delta(a,b,k,i)-(c?delta(c,d,k,i):0)))
   const all=values.flat()
   const sign=all.every(x=>x>0)?'全部提高':all.every(x=>x<0)?'全部降低':'方向未一致'
   const label=c?'('+a+' − '+b+') − ('+c+' − '+d+')':a+' − '+b
   return values.map((v,i)=>[safe(label),i?'ΔAP':'ΔAUC',...v.map(signed),signed(mean(v)),sign])
 })
 const means=r.design.map(([,k,desc,size])=>{
   const rows=byLabel[k]
   return {k,desc,size,auc:mean(rows.map(v=>v.val_auc)),ap:mean(rows.map(v=>v.val_ap)),
    cost:rows.reduce((a,b)=>a+b.card_hours,0),peak:Math.max(...rows.map(v=>v.peak_bytes))/2**30}
 })
 const ref=means[0].auc
 const scale=Math.max(1e-12,...means.map(v=>Math.abs(v.auc-ref)))
 const chart=means.map(({k,auc,ap})=>{
   const v=auc-ref
   return `<div class="diff-row"><b>${safe(k)}</b><span>${num(auc)}</span>
     <svg class="diff-axis" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect class="${v<0?'negative':'positive'}" x="${num(50+50*Math.min(v,0)/scale,4)}" y="3" width="${num(50*Math.abs(v)/scale,4)}" height="4"/><path d="M50 0V10"/></svg>
     <strong>${k==='E'?'参照':signed(v)}</strong><span>${num(ap)}</span></div>`
 }).join('')
 const summary=means.map(({k,desc,size,cost,peak})=>[safe(k),safe(desc),size.toLocaleString('en-US'),num(cost,3),num(peak,3)])
 return `<article class="paper"><div class="linehead"><h2>与主网 E 相差多少？</h2>${badge('训练内 · 三个种子')}</div>
 <div class="diff-chart"><div class="diff-row diff-key"><b>配置</b><span>AUC</span><span>← 低于 E　｜　高于 E →</span><span>ΔAUC</span><span>AP</span></div>${chart}</div>
 ${sub('各项为固定末轮指标的三种子均值。中线是本轮 E 的 AUC，两侧刻度对称，最长条对应本轮最大绝对差。尚无对强树的跨期判定。')}
 ${details('参数、结算卡时与实测峰值',table(['配置','表示','参数量','三次卡时','峰值 / GiB'],summary))}
 </article><article class="paper"><div class="linehead"><h2>哪些差异在三个种子上都成立？</h2>${badge('两项指标逐对核对')}</div>
 ${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值','六个差值'],pairs)}
 ${sub('用未舍入值判断方向。正值表示左项更高，零差或异向均不支持一致改善。训练内的同向结果不能替代跨期置信区间。')}</article>`
}
function followPage(r,view='pwm'){
 const {info,design,key,number,release}=r
 const {progress,record}=trainingPanels(info,design,roundName(r),roundState(r))
 const heading=view==='timeline'?info.rows.length+' 项逐次记录':view==='decisions'?'这一轮如何取舍？':r.question
 const head=(view==='pwm'?'':selectSeries(view,key))+backToRoutes('用户状态演化模型',number)+
    intro('Yambda 5B   /   契约 1.5   /   '+roundName(r),heading,safe(r.summary),roundBadge(r))
 const links=`<div class="links pilot-links">${roundLinks(r)}${a('pwm/'+r.previous,'上一轮')}${a('pwm/agenda','研究方向')}</div>`
 const rules=`<article class="paper bridge-plan"><h2>为何做这一轮</h2><p>${safe(r.prior)}</p>
 <div class="bridge-notes">${r.criteria.map(([h,b],i)=>`<section><h3>0${i+1}　${safe(h)}</h3><p>${safe(b)}</p></section>`).join('')}</div></article>`
 const source=`<article class="paper pilot-method"><h2>可追溯的训练证据</h2>
 <p>只用第 11、13、15、17、19 周为截止点的五个训练窗。第 19 周留出人群不参与拟合参数或统计。每个模型取固定第 10 轮的指标，未查询测试集或锁定集。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+release,'运行版本 '+release.slice(0,7))}${ext(repo+'/blob/'+release+'/doc/pwm/'+key+'.md','预登记方案')}</div></article>`
 if(view==='timeline')return head+links+record+source
 if(view==='decisions')return head+links+rules+(comparisonRows(r)||progress)+source
 return head+links+(info.verified?comparisonRows(r)+progress:progress)+rules+source
}

// 04 §4。固定每轮登记时的主候选，避免把事后挑出的最高分串成一条虚假的提升曲线。
function evidenceTrail(){
 const lineage=[
   ['yambda','1 · 状态令牌','S','pwm_base',pilotInfo],
   ['bridge','2 · 跨周传递','M','pwm_bridge_mean',bridgeInfo],
   ['grouping','3 · 字段分组','G','pwm_balanced_mean',groupingInfo],
   ...followups.map((r,i)=>[r.key,(i+4)+' · '+r.title,r.design[2][1],r.design[2][0],r.info])
 ]
 const rows=lineage.map(([key,title,tag,arm,run])=>{
   const closed=run.rows.filter(r=>r.state==='settled'||r.state==='failed')
   const diff=metric=>{
     if(!run.verified)return '—'
     const get=(name,s)=>run.rows.find(r=>r.arm===name&&r.seed===s)?.[metric]
     const values=seeds.map(s=>get(arm,s)-get('joint_E',s))
     return values.every(Number.isFinite)?signed(values.reduce((s,v)=>s+v,0)/values.length):'—'
   }
   const cost=closed.reduce((n,r)=>n+r.card_hours,0)
   const status=run.stop?'已停止':run.verified?'已核验':'核验前'
   return [a('pwm/'+key,title),safe(tag),closed.length+' / '+run.rows.length+' · '+status,diff('val_auc'),diff('val_ap'),num(cost,2)]
 })
 return `<section class="paper trail">
  <div class="linehead"><h2>每轮主候选与主网 E 的距离</h2>${badge('训练内 · 三个配对种子')}</div>
  ${table(['实验','候选','结算','ΔAUC','ΔAP','全轮卡时'],rows)}
  ${sub('只列事先选定的主候选。正值表示主候选高于同批复训的 E。点击实验查看全部消融和逐种子记录。未核验不展示分数，卡时只计已结算项。')}
  ${sub('各轮复用同一训练内留出人群，不能合并为更多独立样本。这里没有跨期强树比较，尚不能判断是否达到 +0.200 AUC 的目标。')}
 </section>`
}

// 04 §4。每个问题都标明反例。实验进展仍只取执行服务核对过的快照。
const survey='https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/'
const studies=[
 ['近期变化','一周的突降，还是四周的趋势？','算子已检验',
  '同样的活跃水平可能对应相反的轨迹。给同一网络看相邻两段历史，分别提供两段均值、差值或有界差。用一周对照四周。',
  '四周差分若不能稳定优于同容量的水平输入，就停止把改善归给差分。',
  '5 种时间表示已通过昇腾人工输入检查。真实训练要先按第三轮结果固定分组。',
  'case-studies/spotify/README.md#L601-L604','Spotify · 多尺度用户表示'],
 ['数值编码','当大多数值都为零，分段还够用吗？','人工反例',
  '用相同的八段编码比较分位点、固定刻度和按列回退，再用标量投影检查额外计算是否值得。',
  '若稀疏列回退没有同时改善 AUC 和 AP，就不扩大分段搜索。若投影省时但效果下降，单独记为成本取舍。',
  '在有 98% 零值且非零值连续的人工列上，八段中七段达到宽度下限。均匀连续列没有这个现象。真实列的占比未知。',
  'https://arxiv.org/abs/2203.05556','数值嵌入研究'],
 ['逐列历史','先保留每列的变化，再混合字段？','研究提案',
  '现有网络在每周内先把多列压成组。保留同一历史截止，比较逐列时间摘要在分组之前和之后生成的差异。',
  '若同等容量下先编码单列没有稳定优势，就保留较便宜的路径。',
  '拟与现有因果逐列卷积对照。限定 12 周内可见的输入，不增加业务字段。',
  'https://arxiv.org/abs/2310.06625','iTransformer · 变量历史'],
 ['快慢状态','短期波动能否与长期习惯分离？','研究提案',
  '用不同遗忘速度更新两条因果状态。用相同容量、相同速度的双通道排除参数量带来的收益。',
  '若两种速度不能胜过同速双通道，就停止增加状态数量。',
  '沿用同一个任务头，保持端到端纯单网。仅把长期和近期行为分开表示。',
  'case-studies/pinterest/README.md#L464-L468','Pinterest · 长短期兴趣'],
 ['历史相似度','这周像不像他以前的某几周？','研究提案',
  '用当周状态查询严格更早的周。比较相似度分布与直接均值，检验重复出现的行为模式是否被均值掩盖。',
  '若相对同尺寸的均值或时距对照缺少一致改善，就停止检索扩展。',
  '只在用户自己的历史上比较，零历史使用显式空状态，不加入其他用户或树信号。',
  'case-studies/alibaba/README.md#L500-L502','阿里 · 历史相似度'],
 ['多期学习','提前学习变化能否改善远期判断？','待工程扩展',
  '从可见历史中的早期位置预测其后若干周，目标均须在任务锚点内。先以无辅助损失的同结构模型为对照。',
  '若打乱未来顺序后效果不变，或控制额外训练步数后收益消失，就放弃该解释。',
  '现有五窗监督入口不开放该训练目标。此处只记录提案，没有使用未来标签。',
  'case-studies/netflix/README.md#L619-L620','Netflix · 未来窗口']
]
function agendaLink(){
 return groupingInfo?`<div class="agenda-link">${a('pwm/agenda','研究方向与停止条件 →')}<span>用户状态演化 · 已完成的检验与后续假设</span></div>`:''
}
function agendaPage(){
 const recent=currentRound(),g=recent?.info??groupingInfo
 const count=g.rows.filter(r=>r.state==='settled').length
 const status=['settled','started','reserved','queued','failed']
 const words=['已结算','已启动','已预留','待派发','失败']
 const summarize=status.map((x,i)=>({state:x,label:words[i],n:g.rows.filter(r=>r.state===x).length})).filter(x=>x.n)
 const cells=summarize.map(({state,n})=>('<span class="phase-'+state+'"></span>').repeat(n)).join('')
 const detail=summarize.map(({state,label,n})=>`<span><i class="phase-${state}"></i>${label} ${n}</span>`).join('')
 const active=studies.map(([kind,title,stage,idea,stop,note,url,label],i)=>{
   const path=followups.filter(r=>r.topic===i+1), test=path.at(-1)
   if(test)note=test.info.verified?'已核验 '+test.info.rows.length+' 项训练。详细页可查三种子配对差、成本和停止条件。':test.summary
   return `
   <article class="paper agenda-item">
    <header><span class="kicker">0${i+1}　${kind}</span>${test?roundBadge(test):badge(stage,i<2?'warn':'')}</header>
    <h2>${title}</h2><p>${idea}</p>
    <dl><dt>现有证据</dt><dd>${note}</dd><dt>停止条件</dt><dd>${stop}</dd></dl>
    <footer>${ext(url.startsWith('https://')?url:survey+url,label)}${path.map(r=>a('pwm/'+r.key,r.number+' · 查看实验 →')).join('')}</footer>
   </article>`}).join('')
 return `${backToRoutes('用户状态演化模型','研究方向')}
  <h1>用户状态演化的研究进展</h1>
  <p class="lead">用同一训练窗的配对结果选择下一次实验。工程检查和研究提案单独展示。</p>
  <section class="paper agenda-now"><div class="linehead"><h2>${recent?safe(roundName(recent)):'第三轮 · 字段分组'}</h2>${recent?roundBadge(recent):groupingBadge()}</div>
   <div class="agenda-amount"><strong class="agenda-count">${count} / ${g.rows.length}</strong><span>已结算</span>
   <time datetime="${safe(g.date)}">${routeClock(g)} 北京时间核对</time></div>
   <div class="agenda-meter" aria-hidden="true">${cells}</div><div class="agenda-key">${detail}</div>
   <p>${recent?safe(recent.prior)+' '+safe(recent.summary):'把时间注意力限制在当周后，组均值仍有帮助。这一轮固定网络，检验是否需要保留多个字段组。'}已启动包含读取和准备数据，不能据此推断设备利用率。</p>
   <div class="links">${recent?roundLinks(recent)+a('pwm/'+recent.previous,'上一轮证据'):a('pwm/bridge','第二轮 · 配对证据')+a('pwm/grouping','第三轮 · 分组对照')+a('timeline/grouping','逐项进度')+a('decisions/grouping','如何取舍')}</div>
  </section>
  ${evidenceTrail()}
  <div class="linehead agenda-heading"><h2>六个研究问题</h2>${ext(survey+'rsi-framework/design.md#L106-L113','AIResearch · 实验设计')}</div>
  <section class="agenda-grid" aria-label="候选研究方向">${active}</section>
  <p class="sub">研究目标不变。逐期与独立锁定均须对冻结强树和同输入强树严格领先 0.200 AUC，并满足其余判定条件。训练内留出用于选优，不能证明达标。</p>`
}

const backToRoutes=(area,tag)=>`<div class="crumb">${a('routes','← 研究路线')}<span>/</span>${safe(area)}<span>/</span>${safe(tag)}</div>`
const sequenceName={explore:'Yambda · 训练探索',round:'Yambda · 跨期验证',pwm:'用户状态演化 · 合成验证',pilot:'用户状态演化 · 第一轮',bridge:'用户状态演化 · 第二轮',grouping:'用户状态演化 · 第三轮'}
function selectSeries(tab,current='explore'){
 const options=Object.entries(sequenceName).filter(([k])=>(k!=='pilot'||pilotInfo)&&(k!=='bridge'||bridgeInfo)&&(k!=='grouping'||groupingInfo)).map(([k,v])=>[k==='explore'?tab:tab+'/'+k,v])
 options.push(...followups.map(r=>[tab+'/'+r.key,'用户状态演化 · '+roundName(r)]))
 return `<div class="area-switch">${a('routes','← 研究路线')}${pick('series-picker','研究记录',options,current==='explore'?tab:tab+'/'+current)}</div>`
}
const way=(url,name,desc,state='')=>`<a class="way" href="#${url}">
 <span><strong>${safe(name)}</strong>${state}</span><p>${safe(desc)}</p>${arrow}</a>`
const moelink=repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/rsi/decide.py'
function routesPage(){
 const s=statusInfo
 return intro('Panel Lab   /   RSI','研究路线','两条路线从不同角度研究用户行为预测。进入分支查看问题、对照和反例，或回到做决定的那一刻。')+
 `<div class="path-grid">
  <article class="paper path-card">
   <header><span class="path-id">01</span>${badge('真实数据 · Yambda 5B','good')}</header>
   <h2>Yambda 单网与强树</h2>
   ${routeProgress(false)}
   <div class="ways">
    ${way('home/list','训练探索','在训练数据中留出一批用户，分别检验行为特征、网络结构和训练方法带来的变化。',badge(study.groups.length+' 个问题'))}
    ${way('round','跨期验证','在第 23、27 周末分别预测未来四周。保留两项强树对照，另查专家路由是否有用。',badge(phase(),s.stop?'bad':s.verified?'good':'warn'))}
    ${way('decisions/round','下一步怎样选','用两期的专家路由对照决定先研究哪组多任务网络。',badge('分支规则'))}
   </div>
   ${sub('训练探索和跨期验证各自立项。训练内排名不会改变已经选定的跨期候选。')}
   <div class="links">${a('lineage','并行假设')}${a('timeline/round','验证进度')}${a('decisions','决策回放')}</div>
  </article>
  <article class="paper path-card">
   <header><span class="path-id">02</span>${bridgeInfo?badge('真实数据 · 契约 1.5','good'):pilotInfo?badge('真实数据 · 契约 1.4','good'):badge('合成数据 · 机制验证','warn')}</header>
   <h2>用户状态演化模型 <em>PWM</em></h2>
   ${routeProgress(true)}${agendaLink()}
   <div class="ways">
    ${pilotInfo?way('pwm/yambda','第一轮 · Yambda 五窗训练','三组主比较，四组结构消融。固定 3 个种子，只比较训练内留出。',badge(pilotStatus(),pilotInfo.stop?'bad':pilotInfo.verified?'good':'warn')):''}
    ${pilotInfo?.verified?way('pwm/bridge','第二轮 · 组均值与跨周传递','拆开同期令牌、消息来源和每周读出，查看五个问题的配对设计。',bridgeBadge()):''}
    ${[...followups].reverse().map(r=>way('pwm/'+r.key,roundName(r),r.question,roundBadge(r))).join('')}
    ${groupingInfo?way('pwm/grouping','第三轮 · 字段分组','把 346 列按语义、均衡或单组聚合，用三个配对种子比较。',groupingBadge()):''}
    ${way('pwm/bundle','合成对照 · 整体替换','保持训练方法一致，把原有逐列网络换成多组状态模型。在两个合成时期都落后。',badge(pwmDirection(0),'bad'))}
    ${way('pwm/groups','合成对照 · 分组消融','保持参数量一致，比较单组与多组。两期都没有足够证据支持多组更好。',badge(pwmDirection(1)))}
    ${pilotInfo?'':way('decisions/pwm','下一步怎样选','为什么先查末期捷径，再查状态写入？哪项观察能否定这些解释？',badge('待检验'))}
   </div>
   ${sub('五窗训练各轮分别核验。只有训练内结果，尚未做跨期强树比较。')}
   <div class="links">${currentRound()?roundLinks(currentRound()):groupingInfo?a('timeline/grouping','第三轮逐次记录')+a('decisions/grouping','决策规则'):bridgeInfo?a('timeline/bridge','第二轮逐次记录')+a('decisions/bridge','决策规则'):pilotInfo?a('timeline/pilot','逐次记录')+a('decisions/pilot','决策规则'):a('timeline/pwm','执行过程')}${a('pwm/bundle','合成证据')}${a('decisions/pwm','合成回放')}</div>
  </article>
 </div>`
}
function runTable(s){
 return table(['序号','阶段','配置','种子','耗时 / 秒','卡时','状态'],s.steps.map((v,i)=>[
 i+1,role(v),code(v.arm),v.seed,num(v.wall_seconds,1),num(v.card_hours),v.exit_code?'退出 '+v.exit_code:'成功']))
}
function stageHistory(series){
 if(lookupRound(series))return followPage(lookupRound(series),'timeline')
 if(series==='grouping'&&groupingInfo)return groupingRun('timeline')
 if(series==='bridge'&&bridgeInfo)return bridgeRun('timeline')
 if(series==='pilot')return pilotPage('timeline')
 const prefix=selectSeries('timeline',series)
 if(series==='round'){
   const s=statusInfo
   return prefix+intro('Yambda 5B   /   跨期验证','跨期验证进行到哪一步？',
    '按实际执行顺序列出已结算任务。选好强树后再训练两个单网，随后分别在第 23、27 周末预测接下来四周的收听行为。',badge(phase()))+
    `<article class="paper"><div class="linehead"><h2>执行顺序</h2>${a('round','查看验证设计与结果 →')}</div>
     ${sub('核对时间 '+stamp(s.date)+' 北京时间。'+(s.stop?'执行停止，等待核对。':s.pending?'当时在执行 '+role(s.pending)+'，配置 '+code(s.pending.arm)+'，种子 '+s.pending.seed+'。':'已结算 '+s.steps.length+' 项。'))}
     ${s.steps.length?runTable(s):sub('暂无已结算项。')}</article>
     ${sub('公开回执只列每项耗时，不能由此还原精确开工时间。已收到 '+s.comparisons+' / 6 份逐期比较回执。')}`
 }
 const d=pwmData
 return prefix+intro('PWM   /   合成验证','先比较整体，再分解原因',
   '每张实验卡分别训练两种模型，每种跑三个种子。每次训练后，独立预测 A01 和 A02 两个时期。')+
  d.cards.map((c,i)=>{
   const rows=['reference','candidate'].flatMap(arm=>c.costs[arm].map(t=>[
    arm==='candidate'?'多组 PWM':i?'单组 PWM':'smoke',t.seed,t.parameters,num(t.wall,3),...t.inference.map(w=>num(w.wall,3))]))
   return `<article class="paper sequence"><div class="linehead"><h2>${i?'02 · 分组消融':'01 · 整体替换'}</h2>${a(i?'pwm/groups':'pwm/bundle','查看配对结果 →')}</div>
    ${sub(i?'第一张卡两期都没通过，按预案只改分组方式。':'先将原逐列网络整体换成多组状态模型。')}
    ${table(['模型','种子','参数','训练 / 秒','A01 推理 / 秒','A02 推理 / 秒'],rows)}</article>`
  }).join('')+sub('卡片按执行先后展示。卡内并发，表格按模型和种子排列，不能把各行秒数相加当成总时长。'+a('decisions/pwm','回看分支决策 →'))
}
function reasonHistory(series){
 if(lookupRound(series))return followPage(lookupRound(series),'decisions')
 if(series==='grouping'&&groupingInfo)return groupingRun('decisions')
 if(series==='bridge'&&bridgeInfo)return bridgeRun('decisions')
 if(series==='pilot')return pilotPage('decisions')
 const prefix=selectSeries('decisions',series)
 if(series==='round'){
  const s=statusInfo
  const feedback=s.verified?table(['时期','主网','对照','平均 ΔAUC','平均 ΔAP','判定'],s.evidence.filter(r=>r.factor==='moe').map(r=>[
    '第 '+r.week+' 周',code(r.candidate),code(r.reference),code(r.mean_d_auc),code(r.mean_d_ap),safe(r.verdict)])):
    sub(s.stop?'执行已停止，等待核对。':'回传尚未核验完毕，不能提前选择方向。')
  return prefix+intro('Yambda 5B   /   跨期验证','先试专家路由，还是共享头？','两种网络使用同样的数据和种子。主网 E 让不同的专家分担预测，对照 J 使用共享的预测头。')+
   `<article class="paper"><h2>预先写下的选择规则</h2><div class="twos">
    <section><h3>两期都通过</h3><p>先在专家路由下比较 1、4、11 个任务，再看共享头。</p></section>
    <section><h3>两期齐备但未同时通过</h3><p>先在共享头下比较三种任务数，仍保留专家路由的全部对照。这个顺序不能证明共享头更好。</p></section></div>
    ${details('查看第 23、27 周已核验的原始判定',feedback)}
    ${sub('只影响后续研究草案的顺序。两项强树比较独立保留，不调整当前主候选，也不自动启动训练。')}
    <div class="links">${ext(moelink,'查看原选择规则')}${a('round','查看强树对照与进度 →')}</div></article>`
 }
 const c=pwmData.cards
 const show=(i)=>table(['时期','平均 ΔAUC','平均 ΔAP','方向','判定'],c[i].periods.map(v=>[
   safe(v.period),signed(v.judgement.mean_d_auc),signed(v.judgement.mean_d_ap),safe(v.judgement.direction),safe(v.judgement.verdict)]))
 return prefix+intro('PWM   /   合成验证','为什么第二步先查分组？','先读实验前确定的分支规则，展开查看哪些证据改变了研究顺序。')+
 `<article class="paper"><h2>起点 · 完整结构能保留预测信号吗？</h2>
 <div class="twos"><section><h3>整体替换两期都通过</h3><p>保持组数，改用组均值传递和读出。同期令牌也会变化，需进一步拆分。</p></section>
 <section><h3>两期未同时通过</h3><p>保留 STATE 和相同的参数量，只改变分组，查清过早压缩是否损害了效果。</p></section></div>
 ${details('第一步的反馈和分支选择',show(0)+sub('两个时期都更低，进入分组消融。STATE 对照没有触发。'+a('pwm/bundle','核对整体替换 →')))}
 ${details('第二步的反馈和停止依据',show(1)+sub('点估计略高，两期均未通过。按两步上限停止。'+a('pwm/groups','核对分组消融 →')))}
 ${details('事后提出的解释 · 尚未试验','<p>人工轨迹中，改变末期一个无关字段的影响超过连续改变前 11 期信号字段。先只关掉末期捷径（H8），另从原版出发，单独增强组信息写入状态（H7）。各自都要获得双期支持，否则暂缓该解释。</p>'+sub(a('pwm','查看诊断和限制 →')))}
 </article>`
}

function round(){
 const s=statusInfo
 const labels={cpu_train:'强树选参',npu_train:'纯单网训练',npu_predict:'单网推理',cpu_predict:'强树推理',judge:'逐期比较'}
 const stages=Object.entries({cpu_train:24,npu_train:6,npu_predict:12,cpu_predict:6,judge:6}).map(([key,max])=>{
    const n=key==='judge'?s.comparisons:done(key)
    const failures=s.steps.filter(t=>t.backend+'_'+t.role===key&&t.exit_code).length
    const now=key==='judge'?s.queries>n:s.pending&&s.pending.backend+'_'+s.pending.role===key
    const state=failures?badge(failures+' 次失败','bad'):n===max?badge('完成','good'):s.stop?badge('已停止','bad'):now?badge('在途','warn'):n?badge('部分结算'):badge('尚无回执')
    return `<div><b>${labels[key]}</b><span class="numeral">${n} / ${max}</span><progress aria-label="${labels[key]}" max="${max}" value="${n}"></progress>${state}</div>`
 }).join('')
 const text=s.stop?'执行已停止，待对账。没有完整结论。':s.verified?roundNote(s)+' '+roundNext(s):s.finish?'已结束，等待整轮回传核验。':
 s.pending?`快照时正在执行${role(s.pending)}，配置 ${code(s.pending.arm)}，种子 ${s.pending.seed}。`:'等待下一份回执。'
 const symbols={moe:'专家消融',same_input:'同输入强树',frozen:'冻结强树'}
 const evidence=s.verified?table(['判定窗','问题','主网 / 对照','平均 ΔAUC','平均 ΔAP','判定','方向'],s.evidence.map(r=>[
  'W'+r.week,symbols[r.factor],code(r.candidate+' / '+r.reference),code(r.mean_d_auc),code(r.mean_d_ap),safe(r.verdict),safe(r.direction)]))+
  sub('原样引用评测反馈的种子平均差和逐期判定。判定通过也不代表已满足严格的 0.200 挑战和独立锁定要求。'):
  tip('尚无完整、已核验的逐期结论',`已收集 ${s.comparisons} / 6 份比较回执。缺失的结果留空。训练内验证分数不能填入这里。`)
 return backToRoutes('Yambda 单网与强树','跨期验证')+intro('Yambda 5B  /  真实数据  /  契约 1.1','跨期验证 · 单网能领先强树吗？',
  '用截至第 11、13、15、17、19 周的历史训练模型，固定权重，再分别用到第 23、27 周为止的信息预测之后四周的行为。每期都与两项强树对照比较。',badge(phase(),s.stop?'bad':s.verified?'good':'warn'))+
 `<article class="paper"><div class="linehead"><h2>验证进度</h2><span class="muted">证据时间 ${safe(stamp(s.date))} 北京时间</span></div>
 <p>${text}</p><div class="stages">${stages}</div>
 ${sub('跨期验证单独结算 '+num(s.cost,6)+' / 8 卡时。选参使用 CPU，纯单网使用 NPU。运行版本 '+code(study.release)+' 固定。')}</article>
 <section class="twos"><div><h3>主问题 · 纯单网能领先强树多少？</h3>
 <p>LightGBM 在训练侧比较四种输入、两种叶数、三个种子。选定后作为冻结对照与同输入对照。即使两项复用同一棵树，也分别保留问题，不当作独立重复。</p></div>
 <div><h3>消融 · 专家路由是否必要？</h3><p>主网 joint_E 与关闭专家路由的 joint_J 各训练三个种子。树只做对照。验证计划独立冻结，未用训练内探索的结果调换候选。</p></div></section>
 ${evidence}
 ${details('已结算执行记录 · '+s.steps.length+' 项',runTable(s))}
 <div class="links">${a('timeline/round','执行时间线')}${a('decisions/round','路由决策规则')}${a('home/list','回到训练探索 →')}</div>
 ${sub('最终目标需要在每个判定期和独立锁定期，相对两项强树的种子平均 ΔAUC 均严格大于 0.200，且满足约定的严格判定。')}`
}

// PWM 来自独立 CPU 合成演练。图只映射 evaluator 给出的点和区间，和真实跨期验证分开。
const pwmData=JSON.parse($('pwm-evidence').textContent)
const pwmDirection=i=>[...new Set(pwmData.cards[i].periods.map(p=>p.judgement.direction))].join(' / ')
const signed=n=>(n>0?'+':'')+num(n)
function pwmIntervals(card,metric){
 const points=card.periods.flatMap((v,i)=>v.pairs.map((p,j)=>({
   name:v.period,seed:pwmData.seeds[j],y:46+29*(3*i+j)+i*25,
   low:p['ci_'+metric][0],high:p['ci_'+metric][1],value:p['d_'+metric]
 })))
 // 每个问题单独缩放，保留零线，两侧留白。跨图判断大小应看数字。
 const low=Math.min(0,...points.map(r=>r.low)),high=Math.max(0,...points.map(r=>r.high))
 const gap=Math.max((high-low)/15,0.0001)
 const compact=matchMedia('(max-width:565px)').matches
 const width=compact?332:590,seedPos=compact?36:65,ticks=compact?3:5
 const x=t=>(compact?65:115)+(compact?167:354)*(t-low+gap)/(high-low+2*gap)
 const axis=Array.from({length:ticks},(_,i)=>low+(high-low)*i/(ticks-1))
 const point=r=>{
  const dx=x(r.low),end=x(r.high),color=r.high<0?'#ab4424':r.low>0?'#386253':'#77766d'
  return `<g transform="translate(0,${r.y})"><title>${r.name} · ${r.seed} · ${signed(r.value)} [${signed(r.low)}, ${signed(r.high)}]</title>
    <text x="0" y="5">${r.name}</text><text x="${seedPos}" y="5">${r.seed}</text>
    <path stroke="${color}" stroke-width="1.7" d="M${dx},0 H${end} M${dx},-4 v8 M${end},-4 v8"/>
    <circle fill="${color}" cx="${x(r.value)}" r="4.5" stroke="#fffefb" stroke-width="1.2"/>
    <text x="${width-5}" y="5" text-anchor="end" fill="${color}">${signed(r.value)}</text></g>`
 }
 return `<div class="forest"><svg viewBox="0 0 ${width} 260" role="img" aria-label="各判定期和种子下的配对差值和百分之九十五置信区间，下方可展开数值表">
   <text x="0" y="15">时期</text><text x="${seedPos-3}" y="15">种子</text>
   <text x="${width-5}" y="15" text-anchor="end">Δ${metric.toUpperCase()}</text>
   <path stroke="#e7e4db" d="M0,131H${width} M0,25H${width} M0,237H${width}"/>
   ${axis.map(t=>`<path stroke="#efece5" d="M${x(t)},26 V236"/><text text-anchor="middle" x="${x(t)}" y="255">${num(t,3)}</text>`).join('')}
   <path stroke="#8f8c82" stroke-dasharray="3 3" d="M${x(0)},25V237"/>${points.map(point).join('')}
 </svg></div>`
}
matchMedia('(max-width:565px)').addEventListener('change',()=>{
 const chart=document.querySelector('.forest')
 if(!chart)return
 const [,key,metric]=location.hash.split('/')
 chart.outerHTML=pwmIntervals(pwmData.cards[Number(key==='groups')],metric==='ap'?'ap':'auc')
})
const interval=(p,k)=>'['+p['ci_'+k].map(signed).join(', ')+']'
// 00§5.3：与跨期结果独立更新。这里的状态来自已核对的五窗训练任务，不能反推即时卡利用率。
const pilotDesign=[
 ['joint_E','主力单网 E','保留专家路由，检查原有单网的表现。'],
 ['joint_J','容量对照 J','关闭专家路由，与状态模型只差 184 个参数。'],
 ['pwm_base','状态模型','十组字段与每周状态交互，跨周只传递状态。'],
 ['pwm_single','单组压缩','把十组压成一组。较早压缩会损失信息吗？'],
 ['pwm_mean','组均值','用均值代替可学习状态。专门的状态通道有用吗？'],
 ['pwm_block','整块注意力','打开全部历史字段通道。只传状态会漏掉细节吗？'],
 ['pwm_no_conv','去掉逐列卷积','只保留状态演化。单列的时间趋势是否提供额外信号？']
]
const pilotState={queued:'排队',reserved:'已预留',started:'已启动',settled:'已结算',failed:'失败'}
function pilotStatus(){
 if(!pilotInfo)return '暂无公开快照'
 if(pilotInfo.stop)return '已停止 · 待核对'
 if(pilotInfo.verified)return '训练回传已核验'
 const n=pilotInfo.rows.filter(r=>r.state==='settled').length
 const active=pilotInfo.rows.filter(r=>r.state==='started').length
 return n===21?'已结算 · 待核验':`${active} 项执行中 · 已结算 ${n} / 21`
}
// 04 §4。提案只引用冻结版本，不从提案生成任务状态或新成绩。
const bridgeCommit='7e32df1e54d2b59b49d221622775337bac452612'
const bridgeArms={
 M:['pwm_bridge_mean','保留','组均值','当周及过去','STATE'],
 S:['pwm_base','保留','STATE','当周及过去','STATE'],
 B:['pwm_both_mean','保留','组均值','当周及过去','组均值'],
 R:['pwm_readout_mean','保留','STATE','当周及过去','组均值'],
 Lm:['pwm_local_mean','保留','组均值','只看当周','STATE'],
 Ls:['pwm_local_state','保留','STATE','只看当周','STATE'],
 N:['pwm_mean','移除','组均值','当周及过去','组均值']
}
const bridgeQuestions=[
 ['message','跨周传递','M','S','跨周传组均值，能保留更多信息吗？','只改变时间注意力的输入。两组都保留 STATE，并用它读出每周状态。','如果三个种子的 AUC 和 AP 没有一致提高，先暂停这一解释，转看每周读出。'],
 ['local_message','当周对照','Lm','Ls','只看当周，均值的优势还在吗？','把两组时间注意力都限制在当周。逐列卷积依然能看见过去。','若这里的增益足以解释 M 与 S 的差距，就不能把它归因于跨周访问。'],
 ['mean_history','历史访问','M','Lm','让组均值跨周交流，结果会更好吗？','同样用组均值传递信息。只有 M 的时间注意力能访问过去。','若 M 没有一致改善，就没有充分依据为组均值保留跨周注意力。用 S 和 Ls 做平行检验。'],
 ['readout','每周读出','R','S','改在最后一步取均值会怎样？','两组都用 STATE 生成跨周消息，区别只在每周输出前取哪一个向量。','再对比 B 与 M。若改善只出现在一种消息来源下，就保留两种机制互相影响的解释。'],
 ['remove_state','同期令牌','N','B','组均值已接管两步，还需要 STATE 吗？','都用组均值传递和读出，只让 B 在同期字段交互时保留一个额外的 STATE。','如果 N 与 B 接近，优先保留更简单的设计。移除 STATE 也少了 64 个参数，不能排除容量影响。']
]
const bridgeQ=key=>bridgeQuestions.find(q=>q[0]===key)||bridgeQuestions[0]
function bridgePair(key){
 const [, ,left,right,question,design,stop]=bridgeQ(key)
 const row=(name,other)=>{
   const [arm,...values]=bridgeArms[name]
   const route=values.map((v,i)=>{
     const changed=v!==bridgeArms[other][i+1]
     return `<div class="bridge-step${changed?' changed':''}"><span>${['同期 STATE','时间注意力输入','时间访问范围','每周读出'][i]}</span><b>${v}</b>${changed?`<small>${name===left?'本次改动':'配对对照'}</small>`:''}</div>`
   }).join('')
   return `<div class="bridge-row"><div class="bridge-arm"><strong>${name}</strong>${code(arm)}</div>${route}</div>`
 }
 return `<h2>${question}</h2><p>${design}</p>
 <div class="bridge-map">${row(left,right)}${row(right,left)}</div>
 <div class="bridge-logic"><b>${left} − ${right}</b><div><strong>什么结果会改变判断</strong><p>${stop}</p></div></div>${bridgeResults(key)}`
}
function bridgePage(key){
 const active=bridgeQ(key)[0]
 const buttons=bridgeQuestions.map(([name,label],i)=>`<button type="button" aria-pressed="${active===name}" data-bridge="${name}" aria-controls="bridge-answer"><span>0${i+1}</span>${label}</button>`).join('')
 const matrix=table(['编号','模型配方','同期 STATE','传递','可读时间','读出'],Object.entries(bridgeArms).map(([id,[arm,...values]])=>[id,code(arm),...values]))
 const first=pilotInfo?.verified?a('pwm/yambda','回看第一轮 21 项'):''
 return backToRoutes('用户状态演化模型',bridgeInfo?'第二轮 · 契约 1.5':'第二轮设计')+
 intro('Yambda 5B   /   五窗监督研究   /   02','组均值在哪一步起作用？',
 (reviewMatches?'第一轮改用组均值后，训练内留出有改善，但同时改变了三个环节。':'原来的组均值对照同时改变了三个环节。')+'这一轮拆开比较，保留相同的输入、训练步数和任务头。',bridgeBadge())+
 (bridgeInfo?bridgeRun():tip('第二轮设计','当前快照只有预登记方案，不能从第一轮的结果推断第二轮执行进度。'))+
 `
 <article class="paper bridge-study">
 <div class="bridge-picks" role="group" aria-label="选择一项假设">${buttons}</div>
 <section id="bridge-answer" aria-live="polite">${bridgePair(active)}</section>
 ${sub('STATE 用来汇总当周信息，各周共享同一个初始向量。组均值只平均 10 个字段组，不含 STATE。每个差值都按同一种子用第一组减第二组。')}
 </article>
 <article class="paper bridge-plan"><div class="linehead"><h2>如何判断跨周传递的贡献</h2>${badge('9 组 × 3 种子')}</div>
 <div class="bridge-notes"><section><h3>01　先减去当周效应</h3><p>按种子计算 (M − S) − (Lm − Ls)。两对的差别在于是否允许时间注意力读过去。只看 M 与 S 不足以定位收益。</p></section>
 <section><h3>02　再看两个基线</h3><p>七组状态模型与主网 E、容量对照 J 配对。种子为 17、29、43，${bridgeInfo?'共 27 次训练':'拟训练 27 次'}。只取第 10 轮训练内留出，不查测试集。</p></section>
 <section><h3>03　分清证据</h3><p>两台机器都用人工输入检查了七组模型。状态模块在五组中能读取过去，在两组同期对照中不能。这个检查不提供真实 AUC 或跨期结论。</p></section></div>
 ${details('展开七组状态模型的完整配置',matrix)}
 <div class="links">${first}${ext(repo+'/blob/'+bridgeCommit+'/doc/pwm/bridge.md','实验方案与双机证据')}${ext(repo+'/blob/'+bridgeCommit+'/rsi/pwm_pilot.py','冻结配方与比较方向')}</div>
 </article>`
}


// 04§4 两批任务各有自己的登记、配方顺序和三种子回执。同名的 E、J 和 S 仍需本批重训。
const bridgeRelease='e3b18806ca432ab84ab7e712a1b2531da20fc846'
const bridgeStudy='d670c7195b7f6d65cfb826049a8703c0cef787815de1a89c6b832680f4d87044'
const bridgeDesign=[
 ...pilotDesign.slice(0,2),
 ['pwm_bridge_mean','M · 跨周传组均值','保留每周 STATE 读出，改变传递的信息。'],
 ['pwm_base','S · 跨周传状态','原始状态模型，为主比较提供对照。'],
 ['pwm_both_mean','B · 两处取均值','跨周消息与每周读出都用组均值。'],
 ['pwm_readout_mean','R · 只改读出','跨周消息仍用 STATE，最后再取组均值。'],
 ['pwm_local_mean','Lm · 当周组均值','时间注意力只访问本周组均值。'],
 ['pwm_local_state','Ls · 当周状态','时间注意力只访问本周 STATE。'],
 ['pwm_mean','N · 移除 STATE','跨周传递和读出都用组均值，少 64 个参数。']
]
function checkTraining(info,parent,previous,expected,design,stage,earlier=[]){
 if(!info){
   if(previous)throw Error('缺少'+stage+'快照')
   return
 }
 if(!parent?.verified||parent.stop||info.study!==expected||!Number.isFinite(Date.parse(info.date))||
    Object.keys(info).sort().join(',')!=='date,predictions,queries,rows,stop,study,verified'||
    Date.parse(info.date)<Date.parse(parent.date)||info.predictions!==0||info.queries!==0||
    !Array.isArray(info.rows)||info.rows.length!==design.length*seeds.length||
    typeof info.verified!=='boolean'||typeof info.stop!=='boolean'||(info.stop&&info.verified))throw Error(stage+'快照不匹配')
 const references=new Set([...parent.rows,...earlier].map(r=>r.receipt))
 let live=0
 info.rows.forEach((r,i)=>{
   const closed=['settled','failed'].includes(r.state)
   const allowed=['arm','seed','state',...(closed?['card_hours','exit_code']:[]),
     ...(info.verified?['parameters','expected_steps','peak_bytes','receipt','val_auc','val_ap']:[])]
   if(Object.keys(r).length!==allowed.length||allowed.some(k=>!Object.hasOwn(r,k)))throw Error(stage+'存在额外或缺失字段')
   if(!Object.hasOwn(pilotState,r.state)||r.arm!==design[Math.floor(i/seeds.length)][0]||r.seed!==seeds[i%seeds.length]||
      (closed&&(!Number.isInteger(r.exit_code)||!Number.isFinite(r.card_hours)||r.card_hours<0||r.card_hours>2||(r.state==='settled'&&r.card_hours===0)||
        (r.state==='failed')!==(r.exit_code!==0)||(r.state==='failed'&&!info.stop))))throw Error(stage+'状态或计费不匹配')
   if(['started','reserved'].includes(r.state))live++
   if(info.verified){
     if(r.state!=='settled'||!/^[a-f0-9]{64}$/.test(r.receipt)||references.has(r.receipt)||
        ![r.val_auc,r.val_ap].every(x=>Number.isFinite(x)&&x>=0&&x<=1)||
        ![r.parameters,r.expected_steps,r.peak_bytes].every(x=>Number.isSafeInteger(x)&&x>0)||
        r.expected_steps!==info.rows[0].expected_steps)throw Error(stage+'回传不完整')
     references.add(r.receipt)
   }else if(['val_auc','val_ap','receipt','peak_bytes','expected_steps','parameters'].some(k=>Object.hasOwn(r,k)))throw Error(stage+'尚未核验')
 })
 if(live>16||previous&&(Date.parse(info.date)<Date.parse(previous.date)||previous.verified&&!info.verified||
    previous.rows.some((r,i)=>['settled','failed'].includes(r.state)&&
      (r.state!==info.rows[i].state||r.card_hours!==info.rows[i].card_hours||r.exit_code!==info.rows[i].exit_code||
       previous.verified&&['receipt','val_auc','val_ap','parameters','expected_steps','peak_bytes'].some(k=>r[k]!==info.rows[i][k])))))throw Error(stage+'快照滞后或前次结算发生变化')
}
function checkBridge(info,parent,previous){
 checkTraining(info,parent,previous,bridgeStudy,bridgeDesign,'第二轮')
}
function bridgeCount(state){return bridgeInfo.rows.filter(r=>r.state===state).length}
function bridgeStatus(){
 if(!bridgeInfo)return '提案 · 暂无真实训练回传'
 if(bridgeInfo.stop)return '已停止 · 待核对'
 if(bridgeInfo.verified)return '第二轮已核验'
 if(overdue(bridgeInfo))return '快照超过 2 小时'
 if(bridgeCount('settled')===bridgeInfo.rows.length)return '已结算 · 待核验'
 return bridgeCount('started')+' 项已启动 · '+bridgeCount('queued')+' 项排队'
}
const bridgeBadge=()=>badge(bridgeStatus(),bridgeInfo?.stop?'bad':bridgeInfo?.verified?'good':'warn')
function bridgeProgress(){
 const info=bridgeInfo
 const next=info.verified?'查看逐种子结果与配对差 →':'查看 9 组方案与执行状态 →'
 const note=info.stop?'执行已停，保留已结算记录。':info.verified?'第二轮 27 项回传均已核验。只使用训练内留出。':
   '主比较只改跨周传递的信息，比较组均值与 STATE。首轮 21 项已单独核验。'
 return `<div class="route-progress" data-series="bridge">
 <div class="route-meta">${bridgeBadge()}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine('第二轮已结算',bridgeCount('settled'),info.rows.length)}
 <p>${note}</p><p class="route-next">${a('pwm/bridge',next)}</p></div>`
}
function bridgeResults(key){
 if(!bridgeInfo?.verified)return ''
 const [, ,left,right]=bridgeQ(key)
 const byId={E:'joint_E',J:'joint_J',...Object.fromEntries(Object.entries(bridgeArms).map(([k,v])=>[k,v[0]]))}
 // 仅对末轮指标做同种子减法，与 doc/pwm/bridge_review.py 相同。没有预测值、跨期判定或自动晋级。
 const value=(id,seed,k)=>bridgeInfo.rows.find(r=>r.arm===byId[id]&&r.seed===seed)[k]
 const pairs=[[left,right],['M','J'],['M','E']]
 if(key==='message')pairs.splice(1,0,['M','S','Lm','Ls'])
 if(key==='readout')pairs.splice(1,0,['B','M'],['B','R'])
 if(key==='mean_history')pairs.splice(1,0,['S','Ls'])
 const body=pairs.flatMap(([x,y,u,v])=>['val_auc','val_ap'].map(k=>{
    const differences=seeds.map(s=>value(x,s,k)-value(y,s,k)-(u?value(u,s,k)-value(v,s,k):0))
    return [u?'(M − S) − (Lm − Ls)':x+' − '+y,k==='val_auc'?'ΔAUC':'ΔAP',...differences.map(signed),signed(differences.reduce((a,b)=>a+b,0)/seeds.length)]
 }))
 return `<h3>同种子配对差 · 第 19 周训练内留出</h3>${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值'],body)}
 ${sub('正值表示左侧指标更高。M 与 J、E 比较的是整套网络。训练内结果无法判定跨期强树挑战。')}`
}
function bridgeRun(view='bridge'){
 if(!bridgeInfo)return ''
 const info=bridgeInfo
 const {progress,record}=trainingPanels(info,bridgeDesign,'第二轮执行 · 九种配置',bridgeStatus())
 const links=`<div class="links pilot-links">${view==='bridge'?a('pwm/bridge/message','五个研究问题'):a('pwm/bridge','九组配对矩阵')}${a('timeline/bridge','27 项逐次记录')}${a('decisions/bridge','决策回放')}${a('pwm/yambda','回到第一轮')}</div>`
 const source=`<article class="paper pilot-method"><h2>本轮证据从哪里来</h2>
 <p>契约 1.5 的外网训练使用第 11、13、15、17、19 周末五个窗口，取第 19 周的训练内留出。三种子独立训练，第 10 轮取值。测试查询 0 次，未做跨期判定。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+bridgeRelease,'运行版本 '+bridgeRelease.slice(0,7))}${ext(repo+'/blob/'+bridgeRelease+'/doc/pwm/bridge.md','预登记方案')}</div></article>`
 if(view==='bridge')return links+progress+details('核对本轮版本和训练范围',source)
 const head=selectSeries(view,'bridge')+backToRoutes('用户状态演化模型','第二轮')+
    intro('Yambda 5B   /   契约 1.5',view==='timeline'?'27 项逐次记录':'哪些证据会改变判断？','只在第二轮内匹配种子、结构和回执。',bridgeBadge())+links
 if(view==='timeline')return head+record+source
 return head+bridgeQuestions.map(([key,label],i)=>`<article class="paper bridge-study">${details(label,bridgePair(key),i===0)}</article>`).join('')+source
}

// 00 §5.3：只有已登记的分组研究有入口，前两轮快照继续单独核验。
const groupingStudy='4a3985c2ef0d0547403bc6ca3662b793ec7f0efc2a09e9152ca3e6396de5f52e'
const groupingRelease='8b944009ac758f540d0d45f251f20c51b3152a2a'
const groupingDesign=[
 ...bridgeDesign.slice(0,2),
 ['pwm_balanced_mean','G · 均衡分组','同样十个组，每组 34 到 35 个字段。'],
 ['pwm_mean','N · 语义分组','保留前两轮的组均值配方。'],
 ['pwm_single_mean','U · 单组','所有列进入同一个组，主体计算量更小。']
]
function checkGrouping(info,parent,first,previous){
 if(info&&(!/^[0-9a-f]{64}$/.test(groupingStudy)||!/^[0-9a-f]{40}$/.test(groupingRelease)))throw Error('第三轮尚未完成登记')
 checkTraining(info,parent,previous,groupingStudy,groupingDesign,'第三轮',first?.rows)
 if(!info?.verified)return
 const sizes=new Map(parent.rows.map(r=>[r.arm,r.parameters]))
 if(info.rows.some(r=>r.parameters!==(sizes.get(r.arm)??sizes.get('pwm_mean'))||
     r.expected_steps!==parent.rows[0].expected_steps))throw Error('分组实验的容量或训练步数不匹配')
}
const groupCount=state=>groupingInfo.rows.filter(r=>r.state===state).length
function groupingStatus(){
 if(groupingInfo.stop)return '已停止 · 待核对'
 if(groupingInfo.verified)return '第三轮已核验'
 if(overdue(groupingInfo))return '快照超过 2 小时'
 if(groupCount('settled')===groupingInfo.rows.length)return '已结算 · 待核验'
 return groupCount('started')+' 项已启动 · '+groupCount('queued')+' 项排队'
}
const groupingBadge=()=>badge(groupingStatus(),groupingInfo.stop?'bad':groupingInfo.verified?'good':'warn')
function groupingProgress(){
 const info=groupingInfo
 return `<div class="route-progress" data-series="grouping">
 <div class="route-meta">${groupingBadge()}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine('第三轮已结算',groupCount('settled'),info.rows.length)}
 <p>把 346 个字段重新分组，比较均衡组、语义组和单组。${info.verified?'仅作训练内选优。':'整批核验后显示配对差值。'}</p>
 <p class="route-next">${a('pwm/grouping',info.verified?'看三种分组的差别 →':'查看五组任务 →')}</p></div>`
}
function groupingChart(){
 // 数值均为公开列定义中的组宽，图形不使用用户数据或模型权重。
 const lines=[['G','均衡组',[34,34,34,34,35,35,35,35,35,35],'34–35 列 / 组'],
              ['N','语义组',[4,4,8,12,16,20,21,30,35,196],'4–196 列 / 组'],
              ['U','单组',[346],'346 列 / 组']]
 const bars=lines.map(([short,name,widths,legend])=>{
   let from=0
   const bands=widths.map((w,i)=>{
     const band=`<rect x="${from}" width="${w}" y="0" height="14" class="tone-${i%2}"><title>${w} 列</title></rect>`
     from+=w
     return band
   }).join('')
   return `<div class="group-row"><b>${short} · ${name}</b><svg viewBox="0 0 346 14" role="img" aria-label="按宽度排序，${widths.join('、')} 列" preserveAspectRatio="none">${bands}</svg><span>${legend}</span></div>`
 }).join('')
 return `<article class="paper group-layout">
 <div class="linehead"><h2>同一份输入，三种分组</h2>${badge('G、N、U 各 104,697 参数')}</div>
 <p>条带长度代表字段数量。语义组中，最大的一个组容纳了 196 列。将这些列分散到更均匀的组，能否保留更多信息？</p>
 <div class="group-bars">${bars}</div>
 ${details('查看组宽与计算量',table(['分组','每组列数 · 升序','主体乘加量 / 人'],lines.map(([k,name,widths])=>[k+' · '+name,widths.join('、'),k==='U'?'806,400':'6,266,880'])))}
 ${sub('G 与 N 的组数和计算量相同，分组同时改变组宽和成员。U 的计算量更低。乘加量为理论估算，不包含逐列编码、读出与反向计算。')}</article>`
}
function groupingResults(){
 if(!groupingInfo?.verified)return ''
 const arm={E:0,J:1,G:2,N:3,U:4}
 const get=(name,seed,k)=>groupingInfo.rows.find(r=>r.arm===groupingDesign[arm[name]][0]&&r.seed===seed)[k]
 // 只整理回传标量，逐种子做减法。零差和方向不一均不给确定结论。
 const contrasts=[['G','N'],['G','U'],['N','U'],['G','J'],['G','E']]
 const entries=contrasts.map(([x,y])=>{
   const values=['val_auc','val_ap'].map(k=>seeds.map(s=>get(x,s,k)-get(y,s,k)))
   const all=values.flat()
   const direction=all.every(v=>v>0)?'均为正差':all.every(v=>v<0)?'均为负差':'方向未一致'
   return {pair:x+' − '+y,values,direction}
 })
 const rows=entries.flatMap(({pair,values,direction})=>values.map((v,i)=>[pair,i?'ΔAP':'ΔAUC',...v.map(signed),
     signed(v.reduce((a,b)=>a+b,0)/seeds.length),direction]))
 return `<article class="paper"><div class="linehead"><h2>组宽变化后，两项指标同向吗？</h2>${badge('配对 · 训练内')}</div>
 ${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值','六个差值'],rows)}
 ${sub('正值表示左侧指标更高。最后一列按未舍入的三个种子、两项指标一起核对。不能据此作跨期判定。')}</article>`
}
function groupingRun(view='grouping'){
 const info=groupingInfo
 const {progress,record}=trainingPanels(info,groupingDesign,'第三轮执行 · 五种配置',groupingStatus())
 const heading=view==='timeline'?'15 项逐次记录':view==='decisions'?'什么结果会停止这条线？':'字段分得更均衡，会有帮助吗？'
 const head=(view==='grouping'?'':selectSeries(view,'grouping'))+backToRoutes('用户状态演化模型','第三轮')+
    intro('Yambda 5B   /   契约 1.5',heading,'保留组均值传递和读出，固定数值编码、逐列时间卷积和任务头。五组单网分别从头训练。',groupingBadge())
 const links=`<div class="links pilot-links">${view!=='grouping'?a('pwm/grouping','分组对照'):''}${view!=='timeline'?a('timeline/grouping','15 项逐次记录'):''}${view!=='decisions'?a('decisions/grouping','决策回放'):''}${a('pwm/bridge','回到第二轮')}</div>`
 const rules=`<article class="paper bridge-plan"><h2>按什么顺序判断</h2>
 <div class="bridge-notes">
 <section><h3>01　G − N</h3><p>同为十组。三个种子的 AUC 和 AP 全部提高才支持均衡分组。全部降低就停止，方向不同则保留不确定性。</p></section>
 <section><h3>02　G − U 与 N − U</h3><p>两种多组方案若都没有一致优势，保留单组对照，暂停扩大组数。</p></section>
 <section><h3>03　G − J 与 G − E</h3><p>和容量对照、主网比较完整方案。若相对 J 的六个差值均为负，停止追加 G。训练内排名不会更换主网。</p></section>
 </div></article>`
 const source=`<article class="paper pilot-method"><h2>本轮证据从哪里来</h2>
 <p>与前两轮使用同一留出人群。训练窗口截至第 11、13、15、17、19 周，取第 19 周训练内留出的第 10 轮结果。没有查询测试集或启动锁定确认。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+groupingRelease,'运行版本 '+groupingRelease.slice(0,7))}${ext(repo+'/blob/'+groupingRelease+'/doc/pwm/grouping.md','预登记方案')}</div></article>`
 if(view==='timeline')return head+links+record+source
 if(view==='decisions')return head+links+rules+(groupingResults()||progress)+source
 return head+links+progress+groupingResults()+agendaLink()+groupingChart()+rules+source
}
function trainingPanels(info,design,label,status){
 const rows=info.rows, known=info.verified
 const running=rows.filter(r=>r.state==='started').length
 const reserved=rows.filter(r=>r.state==='reserved').length
 const queued=rows.filter(r=>r.state==='queued').length
 const closed=rows.filter(r=>['settled','failed'].includes(r.state))
 const failed=closed.filter(r=>r.state==='failed').length
 const cost=closed.reduce((n,r)=>n+r.card_hours,0)
 const step=(name,n,unit='项')=>`<div><dt>${safe(name)}</dt><dd>${safe(n)} <small>${unit}</small></dd></div>`
 const matrix=design.map(([key,label,desc],i)=>{
   const cells=rows.filter(r=>r.arm===key).map(r=>`<span class="pilot-cell pc-${safe(r.state)}" title="${safe(key)} · 种子 ${safe(r.seed)} · ${pilotState[r.state]}">${known?num(r.val_auc,5):pilotState[r.state]}</span>`)
   return `<div class="pilot-r${i===2?' main':''}" role="row"><div role="rowheader"><b>${label}</b>${code(key)}<p>${desc}</p></div>${cells.map(v=>`<div role="cell">${v}</div>`).join('')}</div>`
 }).join('')
 const progress=`<article class="paper pilot-board"><div class="linehead"><h2>${known?'配对结果 · 末轮留出 AUC':label}</h2><small>截至 ${stamp(info.date)} 北京时间</small></div>
 <dl class="pilot-totals">${step('待派发',queued)}${step('已预留',reserved)}${step('已启动',running)}${step('已结算',closed.length)}${step('失败',failed)}${step('结算卡时',num(cost,2),'h')}</dl>
 ${sub('已启动包含分片解码、模型计算和等待结算，卡时只累计已结算项。')}
 <div class="pilot-matrix" role="table" aria-label="各配置的逐种子${known?'末轮留出 AUC':'任务状态'}">
 <div role="row" class="pilot-r pilot-header"><div role="columnheader">方案与问题</div>${seeds.map(n=>`<div role="columnheader">种子 ${n}</div>`).join('')}</div>${matrix}</div>
 ${sub(known?'矩阵展示原报告的逐种子 AUC，下方可查八位小数值与 AP。':'只有整批回传核验通过后才显示训练内指标。')}</article>`
 const history=table(['配置','种子','状态','退出码','卡时',...(known?['AUC','AP','预计步数','参数量','峰值 / GiB','回执摘要']:[])],rows.map(r=>[
   code(r.arm),safe(r.seed),pilotState[r.state],safe(r.exit_code??'—'),num(r.card_hours),
   ...(known?[num(r.val_auc,8),num(r.val_ap,8),safe(r.expected_steps),safe(r.parameters),num(r.peak_bytes/2**30,3),code(r.receipt)]:[])
 ]))
 const record=`<article class="paper"><div class="linehead"><h2>逐次记录</h2>${badge(status)}</div>${sub('按预登记的配置和种子排列。同一批并发领取，表格顺序不表示先后。')}${history}</article>`
 return {progress,record}
}

function pilotPage(view='pilot'){
 const info=pilotInfo
 if(!info)return backToRoutes('用户状态演化模型','真实数据')+tip('还没有五窗训练的公开快照','无法从合成验证或其他研究的进度推断本轮是否已经启动。')
 const known=info.verified
 const {progress,record}=trainingPanels(info,pilotDesign,'并行训练 · 七种配置',pilotStatus())
 const badgeStatus=badge(pilotStatus(),info.stop?'bad':known?'good':'warn')
 const panel=backToRoutes('用户状态演化模型','Yambda 五窗训练')+
  intro('Yambda 5B   /   真实数据   /   契约 1.4','用户状态演化模型',
   '每周先让不同字段组交换信息，再把用户状态传给下一周。与参数量接近的单网 J 相比，这样做能否更早识别播放下降？',badgeStatus)
 const summary=`<article class="paper pilot-progress"><h2>首轮研究进度</h2>${firstProgress(true)}
 ${reviewMatches?sub('三个种子上，完整模型的 AUC、AP 均低于 J。按原规则停止追加该配置。第二轮单独检验跨周传递和读出。'+ext(repo+'/blob/'+bridgeCommit+'/doc/pwm/yambda-01.md','核对首轮发现')):''}</article>`
 const rules=`<article class="paper"><div class="linehead"><h2>哪些结果会改变下一步？</h2>${badge('训练内选优')}</div>
 <div class="pilot-rules"><div><h3>01　先看整体</h3><p>分别按同一种子比较状态模型与 J。若三次的 AUC 和 AP 都落后，停止追加这套配置。方向不一致就保留疑问。</p></div>
 <div><h3>02　再查机制</h3><p>把四项改动分别与完整状态模型比较。单组或组均值表现相近时，优先保留简单方案。整块注意力更好时，检查跨周状态丢掉了哪些信号。</p></div>
 <div><h3>03　保持边界</h3><p>五窗未接入测试或独立锁定数据。训练内改进还需要跨期对照，无法据此确认相对强树的挑战目标。</p></div></div></article>`
 const links=`<div class="links pilot-links">${a('pwm/yambda','配对矩阵')}${known?a('pwm/bridge','第二轮 · 查看配对研究 →'):''}${a('timeline/pilot','逐次记录')}${a('decisions/pilot','决策规则')}${a('pwm/bundle','回看合成验证')}</div>`
 const method=`<article class="paper pilot-method"><h2>怎样做同条件比较</h2>
 <p>截至第 11、13、15、17、19 周，各取 12 周历史和 346 列，预测未来四周合格播放次数是否下降过半。每组使用种子 17、29、43，批量 512，固定训练 10 轮。</p>
 <p>仅在最后一个训练窗口留出 25% 的用户，取末轮结果。测试查询 0 次，推理任务 0 次。J 与状态模型的差异只能归因于整体方案。使用外网档，负责人采纳，独立技术审计暂停。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/doc/pwm/pilot.md','预登记方案')}${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/rsi/pwm_pilot.py','配方和种子')}${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/contracts/00_constitution.md#53-单人阶段的外网正式发布','适用范围')}</div></article>`
 if(view==='timeline')return selectSeries('timeline','pilot')+panel+summary+links+record
 if(view==='decisions')return selectSeries('decisions','pilot')+panel+summary+links+rules+method
 return panel+summary+links+progress+(known?record:'')+rules+method
}

function pwmPage(key,measure){
 const d=pwmData,groups=key==='groups',card=d.cards[Number(groups)],metric=measure==='ap'?'ap':'auc'
 const label=groups?'单组 PWM':'smoke',route='pwm/'+(groups?'groups':'bundle')
 const choices=[['bundle','01','整体架构','PWM 对 smoke'],['groups','02','分组消融','多组对单组']]
 // 这里的区间数只解释当前图。判定与方向直接取自评测器，不能用图中的配色代替。
 const intervals=card.periods.flatMap(p=>p.pairs.map(row=>row['ci_'+metric]))
 const overlap=intervals.filter(([lo,hi])=>lo<=0&&hi>=0).length
 const note=groups?'两期点估计略高。两臂各有 6,006 个参数，六对的头部 5% lift 均相同。':
   (metric==='ap'?'两个时期的平均 AP 都明显低于对照。':'两个时期的平均 AUC 都接近 0.5。')+'整体替换改变了多项机制，无法仅归因于 STATE。'
 const ranges=overlap?'有 '+overlap+' 个区间覆盖零。':'所有区间上界均低于零。'
 const values=card.periods.map(v=>[
   safe(v.period),v.population.n,num(v.population.positive_rate,4),
   ...['auc','ap'].flatMap(k=>[num(v.candidate.mean[k]),num(v.reference.mean[k]),signed(v.judgement['mean_d_'+k])]),
   num(v.candidate.mean.lift5,3),num(v.reference.mean.lift5,3),badge(v.judgement.verdict,'bad')
 ])
 const lines=card.periods.flatMap(v=>v.pairs.map((p,i)=>[
   v.period,d.seeds[i],...['auc','ap'].flatMap(k=>[
      num(v.candidate.seeds[i][k]),num(v.reference.seeds[i][k]),signed(p['d_'+k]),interval(p,k)]),
   num(v.candidate.seeds[i].lift5,3),num(v.reference.seeds[i].lift5,3),signed(p.d_lift5)
 ]))
 const costs=['candidate','reference'].flatMap(arm=>card.costs[arm].map(x=>[
    arm==='candidate'?'多组 PWM':label,x.seed,x.parameters,num(x.validation),num(x.wall,3),
    ...x.inference.flatMap(t=>[num(t.wall,3),num(t.throughput,2)]),code(x.weights_sha256.slice(0,14))
 ]))
 const commit=repo+'/tree/'+d.commit
 return backToRoutes('用户状态演化模型','合成验证')+intro('PWM  /  合成数据  /  契约 '+d.contract_target,'用户状态演化模型',
  '先把每期的行为分组，结合前几期的记录更新用户状态，再用它预测流失。PWM 是研究代号。当前只训练了监督预测，尚未训练模型预测下一期的行为或状态。',
  badge('合成验证 · 不参与真实排名','warn'))+
  `<section class="pwm-grid"><div class="pwm-rail">
   <h2>研究路径</h2><p>固定主标签、末轮读出、三组种子和两个判定期。先测整体，再追查一个原因。</p>
   <div class="trail">${choices.map(([k,n,t,desc],i)=>`<a href="#pwm/${k}" ${i===Number(groups)?'aria-current="step"':''}>
    <span class="id">${n}</span><span><b>${t}</b><small>${desc}</small></span>${badge(pwmDirection(i),i?'':'bad')}</a>`).join('')}
   <div class="off"><span class="id">—</span><span><b>STATE 消融</b><small>首卡须两期均通过</small></span>${badge('未触发')}</div></div>
   ${sub('整体替换两期均未通过，按原计划进入分组消融。两项均已完成，本轮停止。')}
   <div class="links">${a('timeline/pwm','执行时间线')}${a('decisions/pwm','回放分支决策 →')}</div>
   </div><div class="paper">
   <div class="linehead"><div class="eyebrow">0${groups?2:1} / 配对差值</div>
    <div class="choose">${['auc','ap'].map(k=>`<a href="#${route}/${k}" ${k===metric?'aria-current="true"':''}>${k.toUpperCase()}</a>`).join('')}</div>
   </div><h2>${groups?'单组压缩能解释退化吗？':'完整 PWM 学到了合成信号吗？'}</h2>
   <p>${note}六个 Δ${metric.toUpperCase()} 配对中，${ranges}</p>
   ${pwmIntervals(card,metric)}
   ${sub('圆点为多组 PWM 减去 '+label+'。横线为用户配对重采样 1,000 次的 95% 区间，虚线为零。各卡横轴独立缩放。')}
   </div></section>
   <section class="pwm-evidence">
   <div class="linehead"><h2>逐期证据</h2>${badge('对照 · '+label)}</div>
   ${sub('三个种子各自打分后平均指标。Δ 取自评测器，未合并预测。头部列为 Top 5% lift。')}
   ${table(['时期','人数','正例率','PWM AUC','对照 AUC','ΔAUC','PWM AP','对照 AP','ΔAP','PWM 头部','对照头部','判定'],values)}
   ${details('查看六对种子和置信区间',table(['时期','种子','PWM AUC','对照 AUC','ΔAUC','95% 区间','PWM AP','对照 AP','ΔAP','95% 区间','PWM 头部','对照头部','Δlift'],lines))}
   ${details('查看训练与推理成本',table(['方案','种子','参数','训练内 AUC','训练秒','A01 秒','人数/秒','A02 秒','人数/秒','权重摘要'],costs)+sub('用时取启动器墙钟，人数/秒取 predict 报告。CPU 未测设备显存。每一张卡都重训两臂，重复候选三份权重与第一卡逐字节一致。'))}
   ${details('核对问题、证据和来源',table(['记录','摘要'],[['实验卡',card.card],['父卡',card.parent[0]||'根节点'],['计划',card.plan],['候选配方',card.candidate],['对照配方',card.reference],...card.periods.map(v=>[v.period,v.sha256]),['回传记录',card.receipt]].map(([k,v])=>[k,code(v)]),'pwm-proof')+sub('独立演练 · 数据生成版本 '+d.panel_versions[0]+' · 12 次训练 · 24 次无标签推理 · 4 次比较 · 0 NPU 卡时。摘要供定位，开发回传不能登记或晋级。')+`<div class="links">${ext(commit+'/doc/pwm','研究设计')}${ext(commit+'/rsi/pwm.py','分支规则')}${ext(commit+'/model/pwm.py','代码 '+d.commit.slice(0,7))}</div>`)}
   </section>
   <section class="twos">
   <div><div class="eyebrow">事后诊断 / 人工扰动</div><h2>末期噪声压过历史信号</h2>
   <p>固定三个种子的多组 PWM 权重。在指定人工轨迹上，仅改末期一个无关字段，其影响下界就超过连续改动前 11 期信号字段的影响上界。没有读取标签或运行评分头。</p>
   <div class="links">${ext(repo+'/blob/ab5a82e89c89d5084b00f30569aa099f60cd470f/doc/pwm/round-01.md','查看数值界、反例与推导')}</div></div>
   <div><h3>下一轮要排除的两个解释</h3>
   <p><b>H8 · 末期捷径</b>　先单独关闭捷径，若两期不能同时改善，暂缓这条解释。Yambda 跨期验证中的 E 和 J 已关闭捷径。</p>
   <p><b>H7 · 状态写入</b>　另从原版出发，单独给 STATE 加组均值残差。若中间层响应提高但两期排序不改善，放弃这一解释。</p></div></section>
   ${tip('本轮已停止 · H8 与 H7 均未执行','合成面板只有两个语义组。人工扰动无法说明真实用户中该问题的频率，也无法量化它对 AUC 的贡献。本轮没有检验自监督预训练。')}
   <article class="paper"><div class="linehead"><h2>怎样用真实收听记录验证？</h2>${pilotInfo?a('pwm/yambda','查看五窗训练 →'):badge('未载入五窗进度')}</div>
   <p>首批使用 Yambda 的五个训练窗口，比较 7 种配置，每种配对种子 17、29、43，共 21 次训练。主力单网 E、关闭专家路由的 J 和多组状态模型先比整体表现。状态模型有 104,761 个参数，比 J 多 184 个。三者都关闭末期捷径。</p>
   <p><b>P0 · 信息怎样传递</b>　分别改为单组、组均值和整块因果注意力。若单组或均值不差，暂缓增加分组或状态通道的复杂度。若整块更强，检查状态是否丢掉跨期线索。</p>
   <p><b>P1 · 时间线索</b>　关闭逐列卷积，检查它对状态演化的独立贡献。未来字段分布预测和 P2 潜在状态预测仍待单独验证。</p>
   ${sub('本批只看训练内留出，不查询测试集。已冻结的跨期验证独立执行。')}</article>`
}

function method(){
 return intro('Panel Lab   /   研究方法','证据能支持哪些结论？','这是一份公开数据集上的研究草稿，保留未采用的尝试和未解决的问题。')+
 `<article class="prose">
 <h2>预测对象</h2><p>在 Yambda 5B 中，最近四周至少有 20 次合格播放的用户进入观察。记最近四周的次数为 H，未来四周为 F，只有 2F &lt; H 才算活跃下降，恰好一半计为负例。完整观察期是前提。</p>
 <h2>训练内探索</h2><p>三窗使用第 11、13、15 周，五窗增加第 17、19 周。各自末周按用户留出，独立训练种子 17、29、43。每次按固定十轮的末轮报告记录 AUC、AP。跨末周的绝对得分不可直接归因给模型。</p>
 <p>开发共执行 162 次，成功 157 次，5 次退出 137，原因待查。共生成 54 种配置。86 组对照中有 3 组回顾补充。250 个同种子对可比较，8 个缺失。多次引用同一结果，不增加独立证据，也不重复计费。开发合计 35.528923 卡时，已包含失败尝试。</p>
 <h2>怎样回看一项决定</h2><p>11 个问题根据 22 份原计划事后归类。比较方向表示对照与实验，不代表继承权重或时间先后。执行时间来自训练实际起止，决策依据来自事前记录。前两批没有逐项事前快照。其余批次仅以当时已结算的回执还原手头证据。</p>
 <p>${a('decisions/18','B18 的两轮设置')}在前一批结果齐备前已写明。${a('decisions/20','B20 的播放质量复查')}明确使用先前结果。区分这两种关系，能防止将最终结论回填成实验动机。</p>
 <h2>Yambda 跨期验证与目标</h2><p>实验限定为端到端纯单网。训练期指数移动平均（EMA）只输出一套参数。没有树网融合、树教师或独立网络预测集成。训练内筛选反复接触相同留出，无法证明时间外领先。另见${a('round','跨期验证预先登记的六项比较')}。</p>
 <h2>阅读和核对</h2><p>验证 AUC 衡量排序，AP 为平均精确率。↑、↓、= 表示对照与实验在报告原值上的数值变化，不表示统计显著。正式判定只显示核验后的评测反馈，页面不重新计算指标。时间均为北京时间。</p>
 <p>实验方案只显示科研内容。单次记录展示配方、指标和回执摘要，不含用户级数据、主机位置或授权材料。失联时保留最后可用的快照。网页在前台每 90 秒检查已发布的新版本，源端提交和 Pages 发布各有延迟。</p>
 <p>Yambda 训练探索和跨期验证使用契约 1.1 的版本 ${code(study.release)}。用户状态演化模型分别展示契约 1.3 的合成验证和契约 1.4 的 Yambda 训练内研究，单独记录成本、对照和结论。公开摘录 SHA-256</p><pre>${safe(revision)}</pre>
 <div class="links">${ext(repo+'/tree/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7','实验版本')}${ext(repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/contracts/04_research_contract.md','研究目标')}${ext(repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/contracts/02_eval_contract.md','评测规则')}</div>
 </article>`
}
function focusTopic(){
 document.querySelectorAll('[data-topic]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.topic===selected)))
 $('focus').innerHTML=feature(Q[selected])
}
function render(initial=false){
 const here=location.hash.slice(1)||'home'
 if(here==='paper'){$('paper').focus();return}
 const [route,k,p]=here.split('/')
 let nav='home',content,title
 const q=Object.hasOwn(Q,k), b=Object.hasOwn(B,k)
 const extra=lookupRound(k)
 const scoped=!!extra||k==='round'||k==='pwm'||k==='pilot'||(k==='bridge'&&!!bridgeInfo)||(k==='grouping'&&!!groupingInfo)
 if(route==='routes'){nav='routes';content=routesPage()}
 else if(route==='timeline'){
   nav='timeline'
   if(scoped)title='实验时间线 · '+(extra?roundName(extra):sequenceName[k])
   content=scoped?stageHistory(k):selectSeries('timeline')+timeline(b?Number(k):null)
 }
 else if(route==='lineage'){nav='timeline';title='并行假设';content=selectSeries('timeline')+lineage()}
 else if(route==='decisions'){
   nav='decisions'
   if(scoped)title='决策回放 · '+(extra?roundName(extra):sequenceName[k])
   content=scoped?reasonHistory(k):selectSeries('decisions')+decisions(b?Number(k):20)
 }
 else if(route==='round'){nav='routes';title='Yambda 跨期验证';content=round()}
 else if(route==='pwm'&&(extra||(!k&&currentRound()))){nav='routes';const r=extra||currentRound();title='用户状态演化模型 · '+roundName(r);content=followPage(r)}
 else if(route==='pwm'&&(!k||k==='grouping')&&groupingInfo){nav='routes';title='用户状态演化模型 · 字段分组';content=groupingRun()}
 else if(route==='pwm'&&!k&&bridgeInfo){nav='routes';title='用户状态演化模型 · 第二轮';content=bridgePage()}
 else if(route==='pwm'&&k==='bridge'){nav='routes';title='组均值与跨周传递';content=bridgePage(p)}
 else if(route==='pwm'&&(k==='yambda'||(!k&&pilotInfo))){nav='routes';title='用户状态演化模型 · Yambda';content=pilotPage()}
 else if(route==='pwm'&&k==='agenda'&&groupingInfo){nav='routes';title='用户状态演化模型 · 研究方向';content=agendaPage()}
 else if(route==='pwm'){nav='routes';title='用户状态演化模型 · 合成验证';content=pwmPage(k,p)}
 else if(route==='question'&&q){nav='routes';title=Q[k].short;selected=k;content=detail(Q[k],p)}
 else if(route==='model'&&Object.hasOwn(A,k)){title='配置 '+k;content=record(k)}
 else if(route==='run'&&Object.hasOwn(R,k)){title=k;content=record(R[k].arm,k)}
 else if(route==='models'){title='配置索引';failedOnly=k==='failed';lookup='';content=modelIndex()}
 else if(route==='method'){title='口径与证据';content=method()}
 else {if(q)selected=k;content=home()}
 if(currentPath&&currentPath!==here)scrollPositions.set(currentPath,scrollY)
 const same=currentPath&&currentPath.split('/')[0]==='home'&&route==='home'&&q
 currentPath=here
 document.title=(title||pages[nav])+' · Panel Lab'
 document.querySelectorAll('nav a').forEach(el=>{
    if(nav===el.dataset.page)el.setAttribute('aria-current','page')
    else el.removeAttribute('aria-current')
 })
 const root=$('paper')
 if(!same||!$('focus'))root.innerHTML=content
 else focusTopic()
 if(!initial&&!same)root.focus({preventScroll:true})
 let pos=scrollPositions.get(here)??0
 if(route==='home'&&k&&$('grid'))pos=Math.max(0,$('grid').getBoundingClientRect().top+scrollY-24)
 if(route==='lineage'&&q)pos=Math.max(0,$('line-'+k).getBoundingClientRect().top+scrollY-28)
 if(route==='question'&&p&&document.querySelector('.section-title'))pos=Math.max(0,document.querySelector('.section-title').getBoundingClientRect().top+scrollY-32)
 if(route==='pwm'&&k==='bridge'&&p&&$('bridge-answer')){
   pos=Math.max(0,$('bridge-answer').closest('.bridge-study').getBoundingClientRect().top+scrollY-88)
 }
 if(!same)window.scrollTo(0,pos)
 dataStamp()
}
function interactions(){
 const main=$('paper')
 main.addEventListener('click',event=>{
   const btn=event.target.closest('button')
   if(!btn)return
   const oldFocus=btn.matches(':focus-visible')
   if(btn.dataset.bridge){
     const key=bridgeQ(btn.dataset.bridge)[0]
     currentPath='pwm/bridge/'+key
     history.replaceState(null,'','#'+currentPath)
     main.querySelectorAll('[data-bridge]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
     $('bridge-answer').innerHTML=bridgePair(key)
     return
   }
   if(btn.dataset.topic){
     selected=btn.dataset.topic
     history.replaceState(null,'','#home/'+selected)
     currentPath='home/'+selected
     focusTopic()
     if(matchMedia('(max-width: 860px)').matches)$('focus').scrollIntoView({block:'start'})
   }
   if(btn.dataset.measure||btn.dataset.window||btn.dataset.seed!==undefined){
     const before=btn.getBoundingClientRect().top
     const wasOpen=!!$('focus').querySelector('details[open]')
     if(btn.dataset.seed!==undefined)emphasis=emphasis===Number(btn.dataset.seed)?-1:Number(btn.dataset.seed)
     windowKey=btn.dataset.window||windowKey
     measure=btn.dataset.measure||measure
     const query=btn.dataset.seed!==undefined?'[data-seed="'+btn.dataset.seed+'"]':btn.dataset.window?'[data-window="'+windowKey+'"]':'[data-measure="'+measure+'"]'
     focusTopic()
     if(wasOpen)$('focus').querySelector('details').open=true
     const after=main.querySelector(query)
     if(oldFocus)after.focus({preventScroll:true})
     const shift=after.getBoundingClientRect().top-before
     if(Math.abs(shift)>2)scrollBy(0,shift)
   }
 })
 main.addEventListener('change',({target:t})=>{
   if(t.id==='series-picker')location.hash=t.value
   if(t.id==='compare')location.hash='question/'+selected+'/'+t.value
   if(t.id==='decide-pick')location.hash='decisions/'+t.value
   if(t.id==='timeline-pick')location.hash='timeline/'+t.value
 })
 main.addEventListener('input',({target:t})=>{
   if(t.id==='query'||t.id==='errors'){
     lookup=$('query').value;failedOnly=$('errors').checked
     $('matches').innerHTML=modelTable()
   }
 })
 for(const event of ['pointerover','focusin','pointerout','focusout']){
   main.addEventListener(event,e=>{
     const point=e.target.closest('[data-info]')
     if(point&&$('readout'))$('readout').textContent=event.endsWith('out')?'EMA 时间常数按有效样本计。点选种子突出曲线，点选数据点查看原值。':point.dataset.info
   })
 }
 if('scrollRestoration' in history)history.scrollRestoration='manual'
 window.addEventListener('hashchange',()=>{if(study)render()})
}
function message(v){
 $('message').textContent=v
}
async function getText(path){
 const abort=new AbortController(),timeout=setTimeout(()=>abort.abort(),15000)
 try{
   const resp=await fetch('./'+path,{cache:'no-store',credentials:'omit',redirect:'error',signal:abort.signal})
   if(!resp.ok)throw Error('无法取得公开快照')
   return await resp.text()
 }finally{clearTimeout(timeout)}
}
async function checksum(raw){
 const hash=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(raw))
 return [...new Uint8Array(hash)].map(v=>v.toString(16).padStart(2,'0')).join('')
}
function dataStamp(){
 const tag=localCopy?'离线快照 · ':''
 const footer=$('stamp')
 const r=['pwm','pwm/agenda'].includes(currentPath)?currentRound():roundPath(currentPath)
 if(r){
   footer.textContent=tag+r.number+'核对于 '+stamp(r.info.date)+' 北京时间'+(overdue(r.info)?' · 快照超过 2 小时':'')
   return
 }
 if(groupingInfo&&['pwm','pwm/agenda','pwm/grouping','timeline/grouping','decisions/grouping'].includes(currentPath)){
   footer.textContent=tag+'第三轮核对于 '+stamp(groupingInfo.date)+' 北京时间'+(overdue(groupingInfo)?' · 快照超过 2 小时':'')
   return
 }
 if(currentPath.startsWith('pwm/bridge')||(bridgeInfo&&['pwm','timeline/bridge','decisions/bridge'].includes(currentPath))){
   footer.textContent=tag+(bridgeInfo?'第二轮核对于 '+stamp(bridgeInfo.date)+' 北京时间'+(overdue(bridgeInfo)?' · 快照超过 2 小时':''):'第二轮设计 · 无执行快照')
   return
 }
 // 首页与路线页同时展示两份回传，不能共用一条路线的时间。
 if(document.querySelector('.route-summary')||currentPath==='routes'){
   footer.textContent=tag+'各路线按各自的证据时间更新'
   return
 }
 const onPilot=pilotInfo&&['pwm','pwm/yambda','timeline/pilot','decisions/pilot'].includes(currentPath)
 const info=onPilot?pilotInfo:statusInfo
 footer.textContent=tag+(onPilot?'五窗训练':'跨期验证')+'更新于 '+stamp(info.date)+' 北京时间'+(overdue(info)?' · 超过 2 小时未更新':'')
}
async function refresh(manual=false){
 if(downloading)return
 downloading=true
 $('refresh').disabled=true
 if(manual)message('正在检查已发布的快照…')
 try{
   const embedded=localCopy?JSON.parse($('embedded').textContent):null
   const next=localCopy?embedded.latest:JSON.parse(await getText('latest.json'))
   if(next.schema!==1||!/^[a-f0-9]{64}$/.test(next.study)||!Number.isFinite(Date.parse(next.formal.date)))throw Error('快照格式不匹配')
   if(shellId!==next.shell||next.study!==pinnedStudy){
     message('页面版本已更新，请刷新浏览器重新加载。')
     return
   }
   if(statusInfo&&Date.parse(next.formal.date)<Date.parse(statusInfo.date))throw Error('快照滞后')
   const pilot=next.pilot
   if(pilot&&(pilot.study!=='b98f05b3980ae27a0fe297c3cc8c1bc831c657e234b838ee649f120dc44fa2df'||!Number.isFinite(Date.parse(pilot.date))||
     pilot.queries!==0||pilot.predictions!==0||!Array.isArray(pilot.rows)||pilot.rows.length!==21||
     pilot.rows.some((r,i)=>r.arm!==pilotDesign[Math.floor(i/3)][0]||r.seed!==seeds[i%3]||!Object.hasOwn(pilotState,r.state))))throw Error('五窗快照不匹配')
   if(pilotInfo&&(!pilot||Date.parse(pilot.date)<Date.parse(pilotInfo.date)||(pilotInfo.verified&&!pilot.verified)))throw Error('五窗快照滞后')
   const bridge=next.bridge
   checkBridge(bridge,pilot,bridgeInfo)
   const grouping=next.grouping
   checkGrouping(grouping,bridge,pilot,groupingInfo)
   const latest=checkFollowups(next.followups===undefined?[]:next.followups,pilot,bridge,grouping)
   const checkedReview=await matchesReview(pilot)
   const pilotChanged=JSON.stringify(pilot)!==JSON.stringify(pilotInfo)||JSON.stringify(bridge)!==JSON.stringify(bridgeInfo)||
     JSON.stringify(grouping)!==JSON.stringify(groupingInfo)||JSON.stringify(latest)!==JSON.stringify(followups)
   const start=!study, changed=pilotChanged||JSON.stringify(next.formal)!==JSON.stringify(statusInfo)||revision!==next.study
   if(revision!==next.study){
     const path='study-'+next.study+'.json'
     const raw=localCopy?embedded.raw:await getText(path)
     if(await checksum(raw)!==next.study)throw Error('公开摘录校验不匹配')
     const data=JSON.parse(raw)
     if(data.edition!=='yambda-5b-20261219')throw Error('研究版本不符')
     loadStudy(data);revision=next.study
     if(!localCopy){$('raw-data').href='./'+path;$('raw-data').hidden=false}
   }
   statusInfo=next.formal
   pilotInfo=pilot
   bridgeInfo=bridge
   groupingInfo=grouping
   followups=latest
   reviewMatches=checkedReview
   if(start)render(true)
   else if(changed&&(['routes','round','timeline/round','decisions/round'].includes(currentPath)||
     (pilotChanged&&(['pwm','pwm/agenda','pwm/yambda','timeline/pilot','decisions/pilot','timeline/bridge','decisions/bridge','timeline/grouping','decisions/grouping','pwm/grouping','pwm/bundle','pwm/groups'].includes(currentPath)||roundPath(currentPath)||currentPath.startsWith('pwm/bridge'))))){
     const scroll=scrollY, opened=[...$('paper').querySelectorAll('details')].map(d=>d.open)
     const active=document.activeElement?.id
     render(true)
     $('paper').querySelectorAll('details').forEach((d,i)=>{d.open=!!opened[i]})
     if(active)$(active)?.focus({preventScroll:true})
     window.scrollTo(0,scroll)
   }
   // 只更新概览中的进度片段，保留当前问题、键盘焦点与滚动位置。
   const summary=document.querySelector('.route-summary')
   if(summary&&!start){
     const focused=summary.contains(document.activeElement)?document.activeElement.hash:null
     if(changed||overdue(statusInfo)||(pilot&&overdue(pilot))||(bridge&&overdue(bridge))||(grouping&&overdue(grouping))||(currentRound()&&overdue(currentRound().info))){
       summary.outerHTML=directionsHome()
       if(focused)Array.from(document.querySelectorAll('.route-summary a')).find(el=>el.hash===focused)?.focus({preventScroll:true})
     }
   }
   dataStamp()
   message(!start&&changed?'记录已更新至 '+stamp(pilotChanged&&pilot?(currentRound()?.info??grouping??bridge??pilot).date:statusInfo.date)+' 北京时间。':manual?'已检查，当前为最新发布的快照。':'')
 }catch(_){
   message(study?'更新暂时不可用，已保留上一次核对过的快照。':'未能核对公开快照。请稍后重试或刷新页面。')
   if(!study)$('paper').innerHTML='<p class="loading">研究记录暂不可用。未读取到数据，不能推断实验没有运行。</p>'
 }finally{
   downloading=false;$('refresh').disabled=false
 }
}
interactions()
$('refresh').hidden=localCopy
$('refresh').addEventListener('click',()=>refresh(true))
if(!localCopy){
 setInterval(()=>{if(!document.hidden)refresh()},90000)
 document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()})
}
refresh()
