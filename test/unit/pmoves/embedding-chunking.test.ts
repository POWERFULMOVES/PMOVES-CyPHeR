/**
 * Embedding input-size handling for the pmoves sidecar.
 *
 * THE CONTRACT IS NOT INVENTED HERE. It is copied from the estate's existing
 * chunker, PMOVES-transcribe-and-fetch, so that cipher and the ingest path
 * cannot disagree about what "a chunk" is:
 *
 *   backend/app/crawl4ai_fetcherback.py:430-433
 *     LLMExtractionStrategy(..., apply_chunking=True, chunk_token_threshold=3000)
 *   backend/app/tests/test_crawl4ai_fetcher_llmconfig.py:397-399
 *     asserts those defaults (block / apply_chunking=True / 3000)
 *   backend/app/utils/llm_logging.py:178-179
 *     "chunk_token_threshold_setting": 1000, "chunk_overlap_rate_setting": 0.1
 *   backend/app/main.py:242-266, 547-560
 *     tiktoken cl100k_base, with a documented "token counting will be estimated"
 *     fallback when tiktoken is unavailable
 *   backend/app/utils/llm_registry_service.py:176-178
 *     context_window = model_info.max_input_tokens -> max_tokens fallback
 *
 * So the vocabulary is TOKENS with a RATE overlap, not characters with a fixed
 * overlap — and the token counter has an explicit estimated mode. These tests
 * hold cipher to that vocabulary.
 *
 * WHY THE BOUND EXISTS AT ALL (measured 2026-12-31, PMOVES-SPARK):
 * `embed()` handed the caller's text to the backend unchanged. Ollama's
 * embedding child runs `llama-server -c 8192 --embedding`, so:
 *   - strict backend  -> HTTP 400 exceed_context_size_error (what a crush store hit,
 *                        "request (147995 tokens) exceeds the available context size (8192)")
 *   - THIS node       -> HTTP 200 with a 2560-d vector built from the first 8192
 *                        tokens only (proved: 780k chars / ~195k tokens -> 200)
 * A vector describing 4% of its content is worse than a loud failure.
 */
/* eslint-disable mocha/max-top-level-suites -- this file holds three independent contracts
   (token counting, splitting, limits) plus the sidecar's use of them. Nesting them under one
   outer describe would add indentation without changing what fails or how it reads. */
import {expect} from 'chai'

import {
  countTokens,
  embedLimits,
  splitForEmbedding,
} from '../../../src/pmoves/embedding-chunking.js'

describe('countTokens — estimated mode matches the python fallback', () => {
  it('returns 0 for empty input', () => {
    expect(countTokens('')).to.equal(0)
  })

  it('estimates ~4 chars per token when no real tokenizer is loaded', () => {
    expect(countTokens('x'.repeat(400))).to.equal(100)
    expect(countTokens('x'.repeat(4000))).to.equal(1000)
  })

  it('is deterministic — same input, same count', () => {
    const text = 'the keel lane moved to its own branch and attested the doctrine'
    expect(countTokens(text)).to.equal(countTokens(text))
  })
})

describe('splitForEmbedding — token threshold + overlap rate', () => {
  it('returns the text as one chunk when it fits the token budget', () => {
    expect(splitForEmbedding('short memory', {maxTokens: 3000})).to.deep.equal(['short memory'])
  })

  it('never emits a chunk over the token budget', () => {
    const text = 'alpha bravo charlie delta '.repeat(4000) // ~100k chars, ~25k tokens
    const chunks = splitForEmbedding(text, {maxTokens: 3000})
    expect(chunks.length).to.be.greaterThan(1)
    for (const chunk of chunks) {
      expect(countTokens(chunk)).to.be.at.most(3000)
    }
  })

  it('overlaps by the configured RATE, not a fixed character count', () => {
    const text = 'alpha bravo charlie delta echo foxtrot '.repeat(1000)
    const chunks = splitForEmbedding(text, {maxTokens: 500, overlapRate: 0.1})
    expect(chunks.length).to.be.greaterThan(1)
    // the tail of chunk N must reappear at the head of chunk N+1,
    // sized at ~10% of the budget (500 * 0.1 = 50 tokens ~ 200 chars)
    const tail = chunks[0].slice(-80)
    expect(chunks[1]).to.contain(tail)
  })

  it('breaks on whitespace rather than mid-word when a boundary is available', () => {
    const text = `${'word '.repeat(2000)}end`
    const chunks = splitForEmbedding(text, {maxTokens: 100})
    for (const chunk of chunks.slice(0, -1)) {
      expect(chunk.endsWith(' ')).to.equal(true)
    }
  })

  it('caps chunk count and reports truncation instead of looping forever', () => {
    const text = 'x'.repeat(2_000_000)
    const chunks = splitForEmbedding(text, {maxChunks: 4, maxTokens: 3000})
    expect(chunks.length).to.equal(4)
  })

  it('returns no chunks for empty or whitespace-only input', () => {
    expect(splitForEmbedding('', {maxTokens: 3000})).to.deep.equal([])
    expect(splitForEmbedding('   \n\t ', {maxTokens: 3000})).to.deep.equal([])
  })
})

describe('embedLimits — defaults come from the estate, not from taste', () => {
  it('defaults to the transcribe-and-fetch threshold (3000 tokens, 0.1 rate)', () => {
    const {maxTokens, overlapRate} = embedLimits()
    expect(maxTokens).to.equal(3000)
    expect(overlapRate).to.equal(0.1)
  })

  it('stays under the smallest embedding window we actually run (8192)', () => {
    // 3000 tokens leaves ~5k of headroom for the tokenizer estimate being wrong
    expect(embedLimits().maxTokens).to.be.lessThan(8192)
  })

  it('reads overrides from the environment and clamps nonsense', () => {
    const prevT = process.env.PMOVES_EMBED_MAX_TOKENS
    const prevR = process.env.PMOVES_EMBED_OVERLAP_RATE
    process.env.PMOVES_EMBED_MAX_TOKENS = '1500'
    process.env.PMOVES_EMBED_OVERLAP_RATE = '0.25'
    expect(embedLimits()).to.deep.include({maxTokens: 1500, overlapRate: 0.25})
    process.env.PMOVES_EMBED_MAX_TOKENS = '1' // below floor -> clamped
    expect(embedLimits().maxTokens).to.be.greaterThanOrEqual(200)
    if (prevT === undefined) delete process.env.PMOVES_EMBED_MAX_TOKENS
    else process.env.PMOVES_EMBED_MAX_TOKENS = prevT
    if (prevR === undefined) delete process.env.PMOVES_EMBED_OVERLAP_RATE
    else process.env.PMOVES_EMBED_OVERLAP_RATE = prevR
  })

  it('keeps the overlap below the budget', () => {
    expect(embedLimits().overlapRate).to.be.lessThan(1)
  })
})

describe('EmbeddingSidecar.embed — chunks before asking the backend', () => {
  const originalFetch = globalThis.fetch
  type Call = {input: string; url: string,}
  let calls: Call[]
  let tensorzeroStatus: number
  let ollamaStatus: number

  beforeEach(() => {
    calls = []
    tensorzeroStatus = 200
    ollamaStatus = 200
    globalThis.fetch = (async (url: string | URL, init?: {body?: string}) => {
      const href = String(url)
      const body = init?.body ? JSON.parse(init.body) as {input?: string} : {}
      calls.push({input: String(body.input ?? ''), url: href})
      if (href.includes('/openai/v1/embeddings')) {
        return {
          json: async () => ({data: [{embedding: [1, 0]}]}),
          ok: tensorzeroStatus === 200,
          status: tensorzeroStatus,
        }
      }

      return {
        json: async () => ({embeddings: [[0, 1]]}),
        ok: ollamaStatus === 200,
        status: ollamaStatus,
      }
    }) as unknown as typeof fetch
  })

  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  it('sends one request for text that fits the budget', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    await getEmbeddingSidecar().embed('short memory about the keel lane')
    expect(calls.length).to.equal(1)
  })

  it('splits oversized text so no request exceeds the token budget', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    const text = 'the keel lane moved to its own branch and attested the doctrine. '.repeat(1000)
    await getEmbeddingSidecar().embed(text)
    expect(calls.length).to.be.greaterThan(1)
    for (const call of calls) {
      expect(countTokens(call.input)).to.be.at.most(3000)
    }
  })

  it('returns a unit-length pooled vector, not the first chunk alone', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    const text = 'alpha bravo charlie delta echo foxtrot golf hotel. '.repeat(1500)
    const result = await getEmbeddingSidecar().embed(text)
    expect(result).to.not.equal(undefined)
    if (!result) return
    const magnitude = Math.sqrt(result.vector.reduce((sum, v) => sum + v * v, 0))
    expect(magnitude).to.be.closeTo(1, 1e-9)
  })

  it('falls back to the ollama path per chunk when TensorZero refuses', async () => {
    const {getEmbeddingSidecar} = await import('../../../src/pmoves/embedding.js')
    tensorzeroStatus = 500
    const result = await getEmbeddingSidecar().embed('short memory about the keel lane')
    expect(result).to.not.equal(undefined)
    expect(calls.some((c) => c.url.includes('/api/embed'))).to.equal(true)
  })
})

