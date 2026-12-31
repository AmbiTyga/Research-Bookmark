import {defineConfig} from 'vite'
import tailwindcss from '@tailwindcss/vite'
import {fileURLToPath} from 'node:url'

import {readFile} from 'node:fs/promises'
import {createHighlighterCore} from 'shiki/core'
import {createOnigurumaEngine} from 'shiki/engine/oniguruma'
import python from '@shikijs/langs/python'
import abyss from './themes/abyss.json' with {type:'json'}

const pythonBlocks = {
  name: 'walkthrough-python',
  enforce: 'pre',
  async load(id) {
    if (!id.endsWith('.md?python-blocks')) return
    const path = id.split('?')[0]
    this.addWatchFile(path)
    const source = await readFile(path, 'utf8')
    const highlighter = await createHighlighterCore({
      themes: [abyss], langs: [python], engine: createOnigurumaEngine(import('shiki/wasm')),
    })
    try {
      const snippets = [...source.matchAll(/^```python\r?\n([\s\S]*?)^```[ \t]*$/gm)]
      const blocks = Object.fromEntries(snippets.map(([, text]) => {
        const code = text.replaceAll('\r\n', '\n')
        return [code, highlighter.codeToHtml(code, {lang:'python', theme:'Abyss'})]
      }))
      return 'export default ' + JSON.stringify(blocks)
    } finally {
      highlighter.dispose()
    }
  },
}

export default defineConfig({
  base: './',
  plugins: [pythonBlocks, tailwindcss()],
  server: {fs: {allow: [fileURLToPath(new URL('..', import.meta.url))]}},
})
