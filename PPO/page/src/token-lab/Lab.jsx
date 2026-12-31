import React,{useState,useEffect,useRef} from 'react'
import {ReactFlow,Handle,Background,MarkerType} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import {Workflow,Play,Pause,SkipForward,SkipBack,RotateCcw,Scan,Plus,Minus,Layers,ChartNoAxesColumn,MousePointer2,Gauge,BadgeCheck,Sigma,Target,Activity,RefreshCw,Info,ChevronDown,History} from 'lucide-react'
import './lab.css'
import {positionFor, tokenAt} from './layout.js'
const words=['It','updates','parameters','using','the','negative','gradient','.']
const options=[['It','Gradient','A','This'],['updates','moves','changes','finds'],['parameters','weights','values','models'],['using','by','along','with'],['the','a','an','its'],['negative','positive','computed','current','other'],['gradient','direction','slope','loss'],['.','of',',','to']]
const probs=[[.6,.2,.12,.08],[.45,.25,.2,.1],[.7,.15,.1,.05],[.55,.25,.12,.08],[.8,.1,.06,.04],[.35,.15,.2,.1,.2],[.95,.02,.02,.01],[.85,.08,.05,.02]]
const V=[.4,.45,.5,.55,.5,.55,.85,.95,0],R=[0,0,0,0,0,0,0,1],D=R.map((r,i)=>r+V[i+1]-V[i]),A=[]
for(let i=7;i>=0;i--)A[i]=D[i]+.8*(A[i+1]||0)
const Y=A.map((a,i)=>a+V[i]), mean=a=>a.reduce((s,x)=>s+x,0)/a.length, f=(n,d=4)=>String(+n.toFixed(d)),signed=x=>(x>0?'+':'')+f(x),sq=A.map(a=>a*a)
const grad=probs.map((p,i)=>p.map((v,j)=>A[i]*(v-Number(j===0))/8))
const newP=probs.map((p,i)=>{let exp=p.map((x,j)=>x*Math.exp(-grad[i][j]));return exp.map(x=>x/(mean(exp)*p.length))})
const prefix=i=>words.slice(0,i).join(' ').replace(' .','.')
const phases=['Generate','Reward','Advantage','Losses','Backprop','Update'],starts=[0,16,17,25,26,27]
const ids=['state','actor','sample','critic','gae','reward','value','policy','step']
const names=['Current state','Actor / policy','Sampler','Critic','Advantage','Verifier','Value loss','Policy loss','Optimizer']
const icons=[Layers,ChartNoAxesColumn,MousePointer2,Gauge,Sigma,BadgeCheck,Target,Activity,RefreshCw]
const colors=['#505d72','#2563df','#2563df','#ad6206','#734ace','#108561','#ad6206','#2563df','#bd416a']
const idx=id=>ids.indexOf(id),color=id=>colors[idx(id)]
const latex=String.raw
function MathLine({s}){return <div className="math" dangerouslySetInnerHTML={{__html:katex.renderToString(s,{throwOnError:false})}}/>}
function Sum({terms,div=false}){let [all,set]=useState(false);return <div className="sum">{div?'(' : ''}{(all?terms:terms.slice(0,3)).join(' + ')}{terms.length>3&&!all&&<> + <button title="Expand all terms" onClick={()=>set(true)}>…</button></>}{div?') / 8':''}{all&&<button onClick={()=>set(false)}>Collapse</button>}</div>}
function Row({a,b}){return <div className="row"><span>{a}</span><strong>{b}</strong></div>}
function Bars({i,full=false,draw=false,updated=false}){return <div className={full?'bars full':'bars'}>{(updated?newP[i]:probs[i]).map((p,j)=><div key={j} className={j===0&&draw?'chosen':''}><span>{options[i][j]}</span><div className="meter"><div style={{width:p*100+'%'}}/></div><b>{f(p*100,updated?1:0)}%</b></div>)}</div>}
function Tile({data:d,id,standalone=false}){
let {i,t,active,focus,done}=d,I=icons[idx(id)],draw=t>=16||t%2===1
const formula=[latex`s_t=(x,a_{<t})`, 'πθ = softmax(z)','aₜ ∼ πθ','Vφ(sₜ) ≈ E[Gₜ | sₜ]','Âₜ = δₜ + γλÂₜ₊₁','r₈ = R(x, y)','mean((V − target)²)','−mean(min(ρÂ, clip(ρ)Â))','w ← w − η∇L'][idx(id)]
return <div className={'tile '+(active?'active ':'')+(focus?'focus ':'')+(done?'done':'')} style={{'--c':color(id)}}>
{!standalone&&['top','bottom','left','right'].map(side=>['source','target'].map(type=><Handle key={side+type} type={type} id={side+type} position={side} isConnectable={false}/>))}
<header><I size={19}/>{names[idx(id)]}{active&&<em/>}</header>
<section key={i}>
{id==='state'?<><strong>What is gradient descent?</strong><div className="prefix">{prefix(i)||'Prompt only'}</div></>:id==='actor'?<Bars i={i} draw={draw} updated={t===27}/>:id==='sample'?<><b className="big">{draw?words[i]:'Ready'}</b><small>{draw?'old log p = '+f(Math.log(probs[i][0])):'Awaiting draw '+(i+1)}</small></>:id==='critic'?<><b className="big">{t===27?f(V[i]+A[i]/4):f(V[i],2)}</b><small>{t===27?"Updated · ":""}Before token {i+1}</small></>:id==='reward'?<><b className="big">{t>=16?'+1':'—'}</b><small>{t>=16?'Correct answer':'Needs full answer'}</small></>:id==='gae'?<><b className="big">{t>=17?signed(A[i]):'—'}</b><small>{t>=17?'δ = '+signed(D[i]):'Needs reward'}</small></>:id==='step'?<><b className="big">{t===27?'Updated':t===26?'Gradients':'Waiting'}</b><small>{t===27?'One SGD step':t===26?'Computed, not applied':'No weight changes'}</small></>:<><b className="big">{t<25?'—':f(id==='value'?mean(sq):-mean(A))}</b><small>{t<25?'Needs advantages':t===26?'Backpropagating':'Mean over 8 tokens'}</small></>}
</section><footer>{id==='state'?'sₜ = prompt + prefix':formula}</footer></div>}
const nodeTypes={tile:Tile}
const boardFit = {padding: {x: '32px', top: '32px', bottom: '48px'}}
function Details({id,i,t}){
const p=probs[i],z=p.map(x=>Math.log(x)+3),a=A[i],w=words[i],v=V[i],j=i+1
let title,desc,eq,inputs,out,extra,terms
switch(id){
case 'state':title='Read the prefix';desc='The state contains the question and only the tokens already drawn. Both models can read this state independently.';eq='s_t=(x,a_{<t})';inputs='What is gradient descent?';out=prefix(i)||'Empty prefix';extra=<p>At step {j}, the current prefix contains {i} answer tokens. The next draw cannot influence its own baseline.</p>;break
case 'actor':title='Predict the next token';desc='The actor is the language model. Softmax converts its logits into the policy, a distribution over the next token. The critic does not select a word.';inputs='Question + '+(prefix(i)||'empty prefix');eq='\\pi_\\theta(a_j|s)=\\frac{e^{z_j}}{\\sum_k e^{z_k}}';out='p('+w+') = '+f(p[0]);extra=<><Bars full i={i} draw={t>=16||t%2===1}/><h4>Softmax denominator</h4><Sum terms={z.map(x=>'exp('+f(x)+')')}/><p>These example logits use z = ln(p) + 3. Their exponentials sum to {f(Math.exp(3))}. We use a small candidate set for each prefix.</p></>;break
case 'sample':title='Draw one token';desc='The sampler draws from the actor’s distribution and appends the result to the prefix. The trace replays the same draw every time.';inputs='Policy for token '+j;eq='a_t\\sim\\pi_{\\rm old}(\\cdot|s_t)';out=w+'   ·   ln('+p[0]+') = '+f(Math.log(p[0]));extra=<><h4>New prefix</h4><p>{prefix(j)}</p><p>Store the sampled token and its old log probability for PPO. Sampling itself has no gradient.</p></>;break
case 'critic': title='Estimate the return';desc='The critic learns the value function. It predicts a single number for the whole prefix before the next action. It can also score all prefixes in one causal pass after generation.';inputs='Question + '+(prefix(i)||'empty prefix');eq='V_\\phi(s_t)\\approx\\mathbb{E}_\\pi[G_t\\mid s_t]';out='V(s'+j+') = '+f(v);extra=<><h4>What the critic predicts</h4><MathLine s={"V_\\phi(s_t)=w^\\top h_t+b"}/><p>With a binary final score and γ = 1, this is an estimated chance of success. The prediction for this prefix is {f(v*100)}%, regardless of which token comes next.</p></>;break
case 'reward':title='Score the whole answer';desc='For this teaching example, the verifier accepts the phrase “negative gradient”. A real RLHF reward model can instead learn a score from human preferences.';inputs=prefix(8);eq='r_t=\\mathbf{1}[t=8]\\,R(x,y)';out='[0, 0, 0, 0, 0, 0, 0, 1]';extra=<><h4>Return from token {j} at γ = 1</h4><MathLine s={"G_t=\\sum_{k=t}^8\\gamma^{k-t}r_k"}/><Sum terms={R.slice(i)}/><p>G = 1. Earlier tokens have zero immediate reward, but their returns include the last reward.</p></>;break
case 'gae':title='Work backward from the reward';desc='Generalized advantage estimation combines one-step prediction errors. Each earlier token receives 80% of the next advantage plus its own error.';inputs='r = '+R[i]+', V = '+v+', next V = '+V[j];eq='\\delta_t=r_t+\\gamma V_{t+1}-V_t';out=R[i]+' + '+V[j]+' − '+v+' = '+f(D[i]);extra=<><MathLine s={"\\hat A_t=\\delta_t+\\gamma\\lambda\\hat A_{t+1}"}/><Row a={f(D[i])+' + 0.8 × '+f(A[j]||0,6)} b={f(a,6)}/><h4>Full weighted sum</h4><MathLine s={"\\hat A_t=\\sum_{k=0}^{8-t}(\\gamma\\lambda)^k\\delta_{t+k}"}/><Sum terms={D.slice(i).map((x,k)=>'0.8^'+k+' × ('+f(x)+')')}/><p>γ = 1 and λ = 0.8. The terminal value and the advantage beyond the last token are both zero. This backward calculation runs without autograd.</p></>;break
case 'value':title='Fit the value predictions';desc='The targets are fixed. Only the current critic predictions receive gradients from this loss.';inputs='Old value '+v+' + advantage '+f(a,6);eq='Y_t=V_{\\rm old}(s_t)+\\hat A_t';out='Target = '+f(Y[i],6);extra=<><MathLine s={"L_V=\\frac18\\sum_{t=1}^8(V_\\phi(s_t)-Y_t)^2"}/><Sum terms={Y.map((x,k)=>'('+V[k]+' − '+f(x,7)+')²')} div/><Row a="Mean squared error" b={f(mean(sq),6)}/><MathLine s={"\\partial L_V/\\partial V_t=2(V_t-Y_t)/8"}/><Row a="Value gradient" b={f(-a/4,6)}/></>;break
case 'policy':title='Weight the sampled log probability';desc='Recompute each sampled token’s probability with gradients enabled. On this first pass the new and old probabilities match, so the ratio is 1. Its derivative still carries the policy gradient.';inputs='p = '+p[0]+', old p = '+p[0]+', Â = '+f(a,6);eq='\\rho_t=\\pi_\\theta(a_t|s_t)/\\pi_{\\rm old}(a_t|s_t)';out='ρ = 1, clipped ratio = 1';extra=<><MathLine s={"u_t=\\min(\\rho_t\\hat A_t,\\mathrm{clip}(\\rho_t,0.8,1.2)\\hat A_t)"}/><MathLine s={"L_\\pi=-\\frac18\\sum_{t=1}^8 u_t"}/><Sum terms={A.map(x=>'('+f(-x,7)+')')} div/><Row a="Policy loss" b={f(-mean(A),6)}/><p>At the first pass, ∂Lπ/∂z for “{w}” is {f(a)} × ({p[0]} − 1) / 8 = {f(grad[i][0],7)}. Old probabilities and advantages are constants.</p></>;break
case 'step':title=t===26?'Backpropagate both losses':'Apply one gradient step';desc='This toy optimizer trains independent logits and values with learning rate 1. In an LLM, the same output gradients continue through the transformer via the chain rule.';inputs='Token '+j+' · '+w+' · η = 1';eq='\\frac{\\partial L_\\pi}{\\partial z_j}=\\frac{\\hat A_t}{8}(p_j-\\mathbf1_{j=a_t})';out='Selected logit gradient = '+f(grad[i][0],7);extra=<>{options[i].map((o,k)=><Row key={k} a={o} b={signed(grad[i][k])}/>)}<MathLine s={"z'_j=z_j-\\eta\\,\\partial L_\\pi/\\partial z_j"}/><Row a="Probability after step" b={f(newP[i][0],6)}/><Row a="Value gradient" b={f(-a/4,6)}/><Row a="Value after step" b={f(v+a/4,6)}/><p>backward() computes gradients. step() changes parameters. The verifier stays fixed.</p></>
}
return <><h2>{title}</h2><p>{desc}</p><h4>Input</h4><div className="input">{inputs}</div><h4>Equation</h4><MathLine s={eq}/><div className="output">{out}</div>{extra}</>}

function nextOperation(t){
  const n=t+1
  if(n<16){
    const i=Math.floor(n/2)
    return n%2 ? ['sample','Sampler','Draw token '+(i+1)+' from the policy and append “'+words[i]+'”.']
      : ['actor','Actor / policy + Critic','Use the new prefix to predict token '+(i+1)+' probabilities and the expected return.']
  }
  if(n===16)return ['reward','Verifier','Check the full answer and assign the final reward.']
  if(n<=24){
    const i=24-n
    return ['gae','Advantage · Token '+(i+1),i===7?'Start at the period with zero future value.':'Combine the TD error for “'+words[i]+'” with 80% of the advantage for “'+words[i+1]+'”.']
  }
  if(n===25)return ['policy','Policy loss + Value loss','Average both losses over all eight tokens.']
  if(n===26)return ['step','Backpropagation','Send gradients from both losses back to the actor and critic.']
  if(n===27)return ['step','Optimizer','Apply the gradients to update the logits and values.']
  return ['state','Restart walkthrough','Return to the original prompt and the first token.']
}
function branches(n){
  if(n<16 && n%2===0)return [['actor','Predict token '+(n/2+1)+' probabilities.'],['critic','Estimate the return before token '+(n/2+1)+'.']]
  if(n===25)return [['policy','Measure the policy objective.'],['value','Measure prediction error.']]
  if(n===26)return [['actor','Backpropagate policy loss.'],['critic','Backpropagate value loss.']]
}
function Pair({items,open,focus}){
  return <div className="pair">{items.map(([id,hint])=>{
    const Icon=icons[idx(id)]
    return <button type="button" key={id} className={id===focus?'viewing':''} style={{'--accent':color(id)}} onClick={()=>open(id)}>
      <strong><Icon size={16}/>{names[idx(id)]}</strong>
      {!focus&&<span>{hint}</span>}
    </button>
  })}</div>
}
function UpNext({t,go,inspect,focus}){
  const [id,label,description]=nextOperation(t)
  const Icon=t===27?RotateCcw:icons[idx(id)]
  const next=branches(t+1),current=branches(t)
  return <div className="upnext">
    {current&&<><div className="upmeta">{t===26?'Gradient paths':'In parallel now'}<span>Step {t+1}</span></div><Pair items={current} open={key=>inspect(key,t)} focus={focus}/></>}
    <div className="upmeta">{t===27?'Run complete':next?'Up next · in parallel':'Up next'}<span>{t===27?'28 / 28':'Step '+(t+2)+' / 28'}</span></div>
    {next?<Pair items={next} open={key=>inspect(key,t+1)}/>:<button type="button" className="single" style={{'--accent':color(id)}} onClick={()=>go(t===27?0:t+1)}>
      <strong><Icon size={18}/>{label}</strong><span>{description}</span>
    </button>}
  </div>
}
export function Dashboard({initialFrame=0,initialNode=null}){
const [t,setT]=useState(initialFrame),[playing,play]=useState(false),[speed,rate]=useState(1),[pick,select]=useState(initialNode),[ix,choose]=useState(5),[rf,flow]=useState(null)
const box=useRef()
let phase=starts.filter(x=>x<=t).length-1,i=tokenAt(t,ix),draw=t%2===1,word=words[i]
let active=t<16?(draw?['sample']:['actor','critic']):[['reward'],['gae'],['policy','value'],['step','actor','critic'],['step']][phase-1],focus=pick||active[0]
const [origin,remember]=useState(null)
function inspect(id,n){
  if(id!==focus||n!==t)remember({t,focus,ix})
  play(false);setT(n);select(id)
}
function restore(){
  play(false);setT(origin.t);choose(origin.ix);select(origin.focus);remember(null)
}
const go=n=>{remember(null);play(false);select(null);setT(Math.min(27,Math.max(0,n)))}
function toggle(){remember(null);if(t===27)setT(0);select(null);play(!playing)}
useEffect(()=>{if(!playing)return;if(t===27){play(false);return}let timer=setTimeout(()=>{select(null);setT(t+1)},(phase===0?2600:3800)/speed);return ()=>clearTimeout(timer)},[playing,t,speed])
function keys(e){
  if (e.target.closest('button,select,input,summary,a,[role="button"]')) return
  if (e.key==='ArrowRight'){e.preventDefault();go(t+1)}
  if (e.key==='ArrowLeft'){e.preventDefault();go(t-1)}
  if (e.code==='Space'){e.preventDefault();toggle()}
}
useEffect(()=>{if(!rf)return;let obs=new ResizeObserver(()=>rf.fitView(boardFit));obs.observe(box.current);return()=>obs.disconnect()},[rf])
let nodes=ids.map((id,k)=>({id,type:'tile',position:positionFor(id),data:{i,t,active:active.includes(id),focus:id===focus,done:t>=([0,0,1,0,17,16,25,25,26][k])},ariaLabel:names[k]}))
let edges=[]
function link(a,b,x,y,on,rev=false){let c=on?(rev?'#cf3976':color(b)):'#b4c0d3';edges.push({id:a+b,source:a,target:b,sourceHandle:x+'source',targetHandle:y+'target',type:'smoothstep',animated:on,style:{stroke:c,strokeWidth:on?3:1.7},markerEnd:{type:MarkerType.ArrowClosed,color:c,width:18,height:18}})}
let back=t===26,up=t===27
link('state','actor','right','left',t<16&&!draw)
link('state','critic','bottom','top',t<16&&!draw)
link('actor','sample','right','left',t<16&&draw)
link('sample','reward','bottom','top',t===16)
link('reward','gae','left','right',phase===2)
link('critic','gae','right','left',phase===2)
link('gae','policy','right','top',t===25)
link('gae','value','left','top',t===25)
if(back||up){link('value','critic','top','bottom',true,true);link('policy','actor','left','left',true,true)}
else link('critic','value','left','left',t===25)
link('policy','step','left','right',up);link('value','step','right','left',up)
if(t<15&&draw)link('sample','state','top','top',true)
let status=t<16?draw?'Append “'+word+'” to the prefix':'Actor and critic read the same prefix':t===16?'Score the completed answer':phase===2?'Compute advantage for “'+word+'”':t===25?'Compute both losses across 8 tokens':back?'backward() computes gradients':'step() updates logits and values'
let future=t<({state:0,actor:0,sample:1,critic:0,gae:17,reward:16,value:25,policy:25,step:26}[focus])||(focus==='sample'&&t<16&&!draw)
return <section className="token-lab lab-dashboard" id="walkthrough" aria-label="PPO training dashboard" tabIndex="-1" onKeyDown={keys}>
<nav><b>PPO training</b><details><summary><Info size={16}/> Simulation</summary><div>One simulated PPO update on eight word-level tokens. The numbers are illustrative. Two separate models share the same input. The reward rule is fixed. We omit KL penalties, entropy bonuses and advantage normalization. Click a node to pause and inspect it. Use Space to play or pause and the left and right keys to step.</div></details></nav>
<div className="question"><h2>What is gradient descent?</h2><div className="sentence">{words.map((w,k)=><button key={k} className={(k===i?'current ':'')+(t>=16||k<i||k===i&&draw?'filled':'')} onClick={()=>{if(t>=25){choose(k);play(false)}else go(phase===2?24-k:2*k)}}>{w}</button>)}</div></div>
<div className="stages">{phases.map((n,k)=><button key={n} className={phase===k?'selected':phase>k?'past':''} onClick={()=>go(starts[k])}>{n}</button>)}</div>
<div className="workspace"><div className="graph" ref={box}><ReactFlow style={{position:'absolute',inset:0}} id="token-lab-board" nodes={nodes} edges={edges} nodeTypes={nodeTypes} nodesDraggable={false} nodesConnectable={false} elementsSelectable={false} fitView fitViewOptions={boardFit} minZoom={.22} maxZoom={2.2} onInit={flow} onNodeClick={(_,n)=>inspect(n.id,t)} onPaneClick={()=>{select(null);remember(null)}} preventScrolling={false} zoomOnScroll={false}>
<Background gap={19} color="#ced7e5" size={1.1}/></ReactFlow><div className="zoom">{[Plus,Minus,Scan].map((Ic,k)=><button key={k} title={['Zoom in','Zoom out','Fit graph'][k]} onClick={()=>[()=>rf.zoomIn(),()=>rf.zoomOut(),()=>rf.fitView(boardFit)][k]()}><Ic size={17}/></button>)}</div></div>
<div className="inspector">{origin&&<button type="button" className="returnNode" onClick={restore}><History size={16}/>Back to {names[idx(origin.focus)]}<span>Step {origin.t+1}</span></button>}<aside style={{'--c':color(focus)}}><div className="lab-eyebrow">{React.createElement(icons[idx(focus)],{size:19})}{names[idx(focus)]}<span>Token {i+1} / 8</span></div>
{t===26&&['actor','critic'].includes(focus)&&<div className="output grad">{focus==='actor'?'Policy gradient for “'+word+'” = '+f(grad[i][0],7):'Value gradient = 2 × ('+V[i]+' − '+f(Y[i],7)+') / 8 = '+f(-A[i]/4,7)}<p>Backpropagation uses the forward pass below. The optimizer applies this gradient in the next step.</p></div>}
{future&&<div className="preview">Preview · This operation happens later.</div>}
{t===27&&focus!=="step"&&<p>Details below use the original rollout. The graph shows updated actor and critic outputs.</p>}<Details key={focus+i} id={focus} i={i} t={t}/>
</aside><UpNext t={t} focus={focus} inspect={inspect} go={n=>{if(!n)choose(5);go(n)}}/></div></div>
<div className="transport"><input aria-label="Training step" type="range" min="0" max="27" value={t} onChange={e=>go(+e.target.value)} style={{'--progress':t/27*100+'%'}}/>
<div className="lab-bar"><div className="now"><span>Step {t+1} / 28</span><b>{status}</b></div>
<div className="buttons"><button title="Restart" onClick={()=>{choose(5);go(0)}}><RotateCcw size={17}/></button><button disabled={!t} onClick={()=>go(t-1)}><SkipBack size={16}/>Previous</button><button className="play" onClick={toggle}>{playing?<Pause size={17}/>:<Play size={17}/>}{playing?'Pause':t===27?'Replay':'Play'}</button><button disabled={t===27} onClick={()=>go(t+1)}>Next<SkipForward size={16}/></button><label><select aria-label="Playback speed" value={speed} onChange={e=>rate(+e.target.value)}>{[.5,1,1.5,2,4].map(n=><option value={n} key={n}>{n}×</option>)}</select><ChevronDown size={14}/></label></div></div></div></section>}

export function SectionLab({number, view, openDashboard}) {
  const [selected, select] = useState(null)
  const i = tokenAt(view.t)
  return <aside className="token-lab lab-section" id={'diagram-'+number} tabIndex="-1" aria-labelledby={'lab-title-'+number}>
    <div className="snapshot-meta"><span><Workflow size={16}/> Training trace</span><span>Step {view.t+1} / 28</span></div>
    <h3 id={'lab-title-'+number}>{view.title}</h3>
    <p className="snapshot-caption">{view.caption}</p>
    <div className="snapshot-tiles">{view.nodes.map(id=><button type="button" key={id} aria-label={'Inspect '+names[idx(id)]} aria-expanded={selected===id} onClick={()=>select(selected===id?null:id)}>
      <Tile id={id} standalone data={{t:view.t,i,focus:selected===id,done:true}}/>
    </button>)}</div>
    {selected&&<div className="snapshot-detail" style={{'--c':color(selected)}}><Details key={selected} id={selected} t={view.t} i={i}/></div>}
    <button className="open-lab" onClick={()=>openDashboard(view.t,selected||view.nodes[0])}>Open this step in dashboard ↗</button>
  </aside>
}
