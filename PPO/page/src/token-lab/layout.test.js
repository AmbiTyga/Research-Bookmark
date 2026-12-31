import test from 'node:test'
import assert from 'node:assert/strict'
import {positionFor,stations,tokenAt} from './layout.js'
import early from './sections/group1.json' with {type:'json'}
import middle from './sections/group2.json' with {type:'json'}
import late from './sections/group3.json' with {type:'json'}
import {readFileSync} from 'node:fs'

test('Every chapter opens a valid simulation frame and set of tiles',()=>{
  const sections={...early,...middle,...late}
  const markdown=readFileSync(new URL('../../../Simplified PPO-LLM.md',import.meta.url),'utf8')
  const headings=[...markdown.matchAll(/^# (\d+)\./gm)].map(match=>match[1])
  assert.deepEqual(Object.keys(sections),headings)
  for (const {nodes,t,caption,title} of Object.values(sections)) {
    assert.ok(nodes.length>=2 && nodes.every(id=>Object.hasOwn(stations,id)))
    assert.ok(Number.isInteger(t) && t>=0 && t<28 && title && caption)
    assert.ok(tokenAt(t)>=0 && tokenAt(t)<8)
  }
})
test('Projected station faces and their extruded edges stay separate',()=>{
  const points=Object.keys(stations).map(positionFor)
  for(const [i,a] of points.entries())for(const b of points.slice(i+1)){
    assert.ok(Math.abs(a.x-b.x)>=248 || Math.abs(a.y-b.y)>=171)
  }
})
