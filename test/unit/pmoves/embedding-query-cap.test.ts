/**
 * A QUERY must be truncated, never chunked, and never unbounded.
 *
 * WHY THIS EXISTS (measured 2026-12-31)
 * -------------------------------------
 * The document paths are bounded: `memory-manager.ts` refuses content over 10,000 characters
 * (`MAX_CONTENT_LENGTH`), which is ~2,500 estimated tokens — comfortably under the 8,192-token
 * window that Ollama's embedding child actually runs (`llama-server -c 8192`).
 *
 * The QUERY paths are not. Five call sites hand caller-supplied text straight to
 * `sidecar.embed()`:
 *
 *     memory-routes.ts:96        sidecar.embed(q)
 *     mcp-sse.ts:740, 787        sidecar.embed(query)
 *     mcp-sse.ts:833             sidecar.embed(`${query} ${agentId}`)
 *     mcp-sse.ts:866             sidecar.embed(query)
 *
 * Nothing validates their length, so a search or recall carrying a session-sized query is
 * the one remaining way to ask the embedder for more than it can take — which is exactly the
 * failure that surfaced as `exceed_context_size_error`, `n_prompt_tokens: 147995`, `n_ctx: 8192`.
 *
 * So queries get `embedQuery`, which truncates to the same token budget the chunker uses, in
 * ONE backend call. Chunking a query and mean-pooling the pieces would blur the specificity
 * that makes a retrieval query work, and would cost N sequential calls per search; truncation
 * keeps one vector and still cannot overflow.
 */
/* eslint-disable mocha/max-top-level-suites -- one contract, plus the sidecar's use of it. */
import {expect} from 'chai'

import {countTokens, embedLimits, truncateToTokens} from '../../../src/pmoves/embedding-chunking.js'

describe('truncateToTokens — bound the input, keep the head', () => {
  it('returns text untouched when it already fits', () => {
    const out = truncateToTokens('a short query', 3000)
    expect(out.text).to.equal('a short query')
    expect(out.truncated).to.equal(false)
  })

  it('truncates to the budget and says so', () => {
    const text = 'word '.repeat(10_000) // ~12.5k tokens
    const out = truncateToTokens(text, 3000)
    expect(out.truncated).to.equal(true)
    expect(countTokens(out.text)).to.be.at.most(3000)
    expect(out.text.length).to.be.greaterThan(0)
  })

  it('keeps the beginning, which is where the query intent lives', () => {
    const text = `FIND-THIS-FIRST ${'filler '.repeat(20_000)}`
    const out = truncateToTokens(text, 3000)
    expect(out.text.startsWith('FIND-THIS-FIRST')).to.equal(true)
  })

  it('is a no-op for empty input and never returns a negative budget', () => {
    expect(truncateToTokens('', 3000).text).to.equal('')
    const out = truncateToTokens('anything', 0)
    expect(out.text.length).to.be.at.most(8) // clamped budget, not a crash or an empty string
  })
})

describe('EmbeddingSidecar.embedQuery — one call, bounded, never overflow', () => {
  const originalFetch = globalThis.fetch
  let calls: {input: string; url: string}[]

  beforeEach(() => {
    calls = []
    globalThis.fetch = (async (url: string | URL, init?: {body?: string}) => {
      const href = String(url)
      const body = init?.body ? (JSON.parse(init.body) as {input?: string}) : {}
      calls.push({input: String(body.input ?? ''), url: href})
      const payload = href.includes('/openai/v1/embeddings')
        ? {data: [{embedding: [1, 0, 0]}]}
        : {embeddings: [[1, 0, 0]]}
      return {
        json: async () => payload,
        ok: true,
        status: 200,
        text: async () => JSON.stringify(payload),
      }
    }) as unknown as typeof globalThis.fetch
  })

  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  it('sends an oversized query as ONE truncated request, not N chunks', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    const sidecar = getEmbeddingSidecar()
    const huge = 'query-intent ' + 'noise '.repeat(40_000) // ~50k tokens
    const result = await sidecar.embedQuery(huge)

    expect(result).to.not.equal(null)
    expect(calls.length).to.equal(1, 'a query must not fan out into multiple backend calls')
    expect(countTokens(calls[0].input)).to.be.at.most(embedLimits().maxTokens)
  })

  it('does not silently drop a normal-sized query', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    const sidecar = getEmbeddingSidecar()
    const result = await sidecar.embedQuery('how do I rotate the chit passphrase')
    expect(result).to.not.equal(null)
    expect(calls.length).to.equal(1)
    expect(calls[0].input).to.equal('how do I rotate the chit passphrase')
  })

  it('returns null for an empty query instead of asking the backend for a junk vector', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    const sidecar = getEmbeddingSidecar()
    const result = await sidecar.embedQuery('   ')
    expect(result).to.equal(null)
    expect(calls.length).to.equal(0)
  })
})
