import React, {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import {ArrowRight, ArrowUpRight, List, X} from 'lucide-react'
import {Button} from './components/ui/button'
import {Dashboard, SectionLab} from './token-lab/Lab'
import early from './token-lab/sections/group1.json'
import middle from './token-lab/sections/group2.json'
import late from './token-lab/sections/group3.json'
const sectionViews = {...early,...middle,...late}
import source from '../../Simplified PPO-LLM.md?raw'
import highlightedPython from '../../Simplified PPO-LLM.md?python-blocks'
import '@fontsource-variable/archivo'
import 'katex/dist/katex.min.css'
import '@xyflow/react/dist/style.css'
import './style.css'

const parts = source.trim().split(/^# /m).slice(1).map(part => {
  const newline = part.indexOf('\n')
  return {title:part.slice(0,newline), body:part.slice(newline).trim()}
})
const chapters = parts.slice(1)
const num = n => String(n).padStart(2,'0')
const link = n => n ? '#section-'+n : '#overview'
const shortTitle = title => title.replace(/^\d+\. (?:Step \d+ — )?/,'')
function Prose({children, number}) {
  // Keep Python and diagram fences literal while adapting the document’s TeX delimiters.
  const md = children.split(/(^```[^\n]*\n[\s\S]*?^```\s*$)/gm).map((s,i)=> i%2 ? s :
    s.replace(/\\\[([\s\S]*?)\\\]/g, (_,m)=>'$$\n'+m.trim()+'\n$$')
     .replace(/\\\((.+?)\\\)/g, (_,m)=>'$'+m+'$')).join('')
  return <div className="prose"><Markdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{
    table: props=><div className="table-scroll"><table {...props}/></div>,
    pre: ({children})=> {
      const {className, children: code} = children.props
      if (className==='language-mermaid') return <p><a href={'#diagram-'+number}>View section diagram ↗</a></p>
      if (className==='language-python' && highlightedPython[code]) {
        return <div className="python-block" dangerouslySetInnerHTML={{__html:highlightedPython[code]}}/>
      }
      return <pre>{children}</pre>
    }
  }}>{md}</Markdown></div>
}

function Plot(){
  const [positive,setPositive]=useState(true)
  return <figure className="plot">
    <figcaption><span><i/> PPO clipping</span><a href={link(12)} aria-label="Read the PPO clipping section"><ArrowUpRight size={18}/></a></figcaption>
    <svg viewBox="0 0 440 226" role="img" aria-label={'PPO clipped objective versus probability ratio for advantage '+(positive?'plus':'minus')+' one'}>
      <defs><pattern id="grid" width="38" height="27" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1.15" fill="#b9c4b9"/></pattern></defs>
      <rect x="44" y="18" width="365" height="162" fill="url(#grid)"/>
      <rect x="154" y="18" width="146" height="162" fill="#408061" opacity=".09"/>
      <g stroke="#829486" strokeDasharray="4 5"><path d="M154 18V180 M300 18V180"/></g>
      <g stroke="#777e74" fill="none"><path d="M44 18V180H409"/></g>
      <path d={positive?'M44 166L409 31':'M44 31L409 166'} stroke="#a0aba1" strokeWidth="2" strokeDasharray="5 5" fill="none"/>
      <path d={positive?'M44 166L300 71.3H409':'M44 71.7H154L409 166'} stroke="#176048" strokeWidth="4" fill="none"/>
      <circle cx={positive?300:154} cy={positive?71.3:71.7} r="6" fill="#f4f3ed" stroke="#176048" strokeWidth="3"/>
      <g className="axis" textAnchor="middle"><text x="154" y="200">0.8</text><text x="227" y="200">1.0</text><text x="300" y="200">1.2</text></g>
      <text className="axis" x="409" y="221" textAnchor="end">Probability ratio →</text>
    </svg>
    <div className="plot-foot"><span>Advantage</span><div>{[true,false].map(p=><button key={String(p)} aria-pressed={p===positive} onClick={()=>setPositive(p)}>{p?'+1':'−1'}</button>)}</div></div>
  </figure>
}

function App(){
  const dialog=useRef(null)
  const [lab,setLab]=useState({key:0})
  function openDashboard(initialFrame,initialNode) {
    setLab(previous=>({key:previous.key+1,initialFrame,initialNode}))
    requestAnimationFrame(()=>{
      location.hash='walkthrough'
      document.getElementById('walkthrough')?.focus({preventScroll:true})
      document.getElementById('walkthrough')?.scrollIntoView({block:'start'})
    })
  }
  useEffect(()=>{
    // Keep bookmarks shared before the dashboard anchor was renamed.
    if (location.hash==='#token-lab') history.replaceState(history.state, '', '#walkthrough')
    document.getElementById(location.hash.slice(1))?.scrollIntoView()
  },[])
  const menu=()=>dialog.current.showModal()
  const [intro,...rest]=parts[0].body.split('\n\n')
  return <>
    <a className="skip" href="#reading">Skip to reading</a>
    <header className="top"><a href={link(0)} aria-label="Walkthrough overview" className="brand"><img src={import.meta.env.BASE_URL+'logo-black.png'} alt="AmbiTyga"/></a><span className="brand-rule"/><span className="top-label">Research notebook</span><Button className="contents-button" variant="outline" onClick={menu}><List size={17}/> Contents</Button></header>
    <dialog ref={dialog} aria-labelledby="contents-title" onClick={e=>{if(e.target===dialog.current)dialog.current.close()}}><div className="menu"><div className="menu-head"><h2 id="contents-title">Contents</h2><Button variant="ghost" onClick={()=>dialog.current.close()} aria-label="Close contents"><X/></Button></div>
    {[parts[0],...chapters].map((s,i)=><a href={link(i)} key={i} onClick={()=>dialog.current.close()}><small>{num(i)}</small>{i?shortTitle(s.title):'Overview'}</a>)}</div></dialog>
    <main id="reading" tabIndex="-1"><div id="overview" className="hero"><div className="hero-text"><div className="eyebrow"><span className="bar"/> Reinforcement learning</div>
    <h1 tabIndex="-1">{parts[0].title.split(' — ')[0]} <span>— {parts[0].title.split(' — ').slice(1).join(' — ')}</span></h1>
    <div className="meta"><span>{chapters.length} sections</span><b>·</b><span>12 training steps</span><b>·</b><span>2 examples</span></div>
    <Button asChild className="primary"><a href={link(1)}>Start walkthrough <ArrowRight/></a></Button></div><Plot/></div>
    <section className="intro"><div className="rail-label">Overview</div><div><Prose>{intro+'\n\n'+rest.join('\n\n')}</Prose></div></section>
    <Dashboard key={lab.key} initialFrame={lab.initialFrame} initialNode={lab.initialNode}/>
    <section className="index"><h2>Contents</h2><div>{chapters.map((s,i)=><a key={i} href={link(i+1)}><small>{num(i+1)}</small><span>{shortTitle(s.title)}</span><ArrowUpRight size={16}/></a>)}</div></section>
    {chapters.map((section,i)=>{
      const number=i+1
      return <section key={number} aria-labelledby={'section-'+number}>
        <hr className="section-divider"/>
        <div className="chapter-title"><h2 id={'section-'+number} tabIndex="-1">{section.title}</h2></div>
        <div className="chapter"><article><Prose number={number}>{section.body}</Prose></article><SectionLab number={number} view={sectionViews[number]} openDashboard={openDashboard}/></div>
      </section>
    })}</main>
    </>
}
createRoot(document.getElementById('root')).render(<App/>)
