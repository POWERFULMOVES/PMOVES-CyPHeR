/**
 * Input-size handling for the pmoves embedding sidecar.
 *
 * The contract is NOT invented here. It is taken from the estate's existing
 * chunker, PMOVES-transcribe-and-fetch, so cipher and the ingest path cannot
 * disagree about what "a chunk" is:
 *
 *   crawl4ai_fetcherback.py:430-433   apply_chunking=True, chunk_token_threshold=3000
 *   tests/test_crawl4ai_fetcher_llmconfig.py:397-399   asserts those defaults
 *   utils/llm_logging.py:178-179      chunk_token_threshold_setting 1000,
 *                                     chunk_overlap_rate_setting 0.1
 *   main.py:242-266, 547-560          tiktoken cl100k_base, with a DECLARED
 *                                     "token counting will be estimated" fallback
 *
 * So: tokens as the unit, a RATE for overlap, and an estimate as an explicit
 * mode rather than a silent one. This module supplies the same vocabulary in
 * TypeScript, with the swap point for a real tokenizer left open.
 *
 * WHY: measured 2026-12-31 on PMOVES-SPARK, Ollama's embedding child runs
 * `llama-server -c 8192 --embedding`. A caller that sends the whole string gets
 * either HTTP 400 exceed_context_size_error (strict backend) or HTTP 200 with a
 * vector built from the first 8192 tokens only (this node - proved with 780k
 * chars / ~195k tokens). A vector describing 4% of its content is worse than a
 * loud failure, so the split happens here, before the backend is asked.
 */

/** Characters per token in the estimate. Matches the python fallback's posture. */
const CHARS_PER_TOKEN = 4

const DEFAULT_MAX_TOKENS = 3000 // crawl4ai_fetcherback.py:430-433
const DEFAULT_OVERLAP_RATE = 0.1 // llm_logging.py:178-179
const DEFAULT_MAX_CHUNKS = 64
const MIN_MAX_TOKENS = 200

export type EmbedLimits = {
  maxChunks: number
  maxTokens: number
  overlapRate: number
}

export type SplitOptions = {
  maxChunks?: number
  maxTokens?: number
  overlapRate?: number
}

function envInt(name: string, fallback: number, floor: number): number {
  const raw = process.env[name]
  if (raw === undefined || raw.trim() === '') return fallback
  const parsed = Number.parseInt(raw, 10)
  if (!Number.isFinite(parsed)) return fallback
  return Math.max(floor, parsed)
}

function envRate(name: string, fallback: number): number {
  const raw = process.env[name]
  if (raw === undefined || raw.trim() === '') return fallback
  const parsed = Number.parseFloat(raw)
  if (!Number.isFinite(parsed) || parsed < 0) return fallback
  return Math.min(parsed, 0.9) // an overlap at or above the budget cannot progress
}

/**
 * Read fresh on every call, never cached, so a loader can supply the value
 * without a rebuild (the same reason embedLimits exists as a function rather
 * than a constant).
 */
export function embedLimits(): EmbedLimits {
  return {
    maxChunks: envInt('PMOVES_EMBED_MAX_CHUNKS', DEFAULT_MAX_CHUNKS, 1),
    maxTokens: envInt('PMOVES_EMBED_MAX_TOKENS', DEFAULT_MAX_TOKENS, MIN_MAX_TOKENS),
    overlapRate: envRate('PMOVES_EMBED_OVERLAP_RATE', DEFAULT_OVERLAP_RATE),
  }
}

/**
 * Estimated token count.
 *
 * This is the chars/4 estimate, matching the declared fallback in
 * `main.py:266`. It is deliberately conservative for English prose and it is
 * the documented swap point: when a real tokenizer (js-tiktoken, cl100k_base)
 * is added, only this function changes and every budget below stays correct.
 */
export function countTokens(text: string): number {
  if (text.length === 0) return 0
  return Math.ceil(text.length / CHARS_PER_TOKEN)
}

/**
 * Split text to fit an embedding window.
 *
 * Guarantees, in order of importance:
 *   1. no returned chunk exceeds `maxTokens` (estimate)
 *   2. consecutive chunks overlap by `overlapRate` of the budget, so a sentence
 *      straddling a boundary is representable in at least one chunk
 *   3. breaks land on whitespace when one is available in the back half of the
 *      window, so a chunk does not begin or end mid-word
 *   4. at most `maxChunks` are produced; beyond that the tail is DROPPED, which
 *      is why the caller must log the chunk count rather than stay quiet
 */
export function splitForEmbedding(text: string, options: SplitOptions = {}): string[] {
  const limits = embedLimits()
  const maxTokens = options.maxTokens ?? limits.maxTokens
  const overlapRate = options.overlapRate ?? limits.overlapRate
  const maxChunks = options.maxChunks ?? limits.maxChunks

  const trimmed = text.trim()
  if (trimmed.length === 0) return []
  if (countTokens(trimmed) <= maxTokens) return [trimmed]

  const maxChars = Math.max(1, Math.floor(maxTokens * CHARS_PER_TOKEN))
  const overlapChars = Math.min(
    Math.floor(maxTokens * overlapRate * CHARS_PER_TOKEN),
    Math.floor(maxChars / 2),
  )

  const chunks: string[] = []
  let start = 0

  while (start < trimmed.length && chunks.length < maxChunks) {
    let end = Math.min(start + maxChars, trimmed.length)

    if (end < trimmed.length) {
      // Back off to the last whitespace in the tail 40% of the window, so the
      // chunk ends on a boundary without shrinking the window to nothing.
      const floor = start + Math.floor(maxChars * 0.6)
      const boundary = trimmed.lastIndexOf(' ', end)
      if (boundary >= floor) end = boundary + 1
    }

    chunks.push(trimmed.slice(start, end))
    if (end >= trimmed.length) break
    start = Math.max(start + 1, end - overlapChars)
  }

  return chunks
}

/**
 * Bound a text to a token budget by keeping its HEAD.
 *
 * This is the query counterpart to splitForEmbedding, and the difference is deliberate.
 * A retrieval query is one semantic pointer; chunking it and mean-pooling the pieces would
 * blur exactly the specificity that makes it retrieve anything, and would cost N sequential
 * backend calls per search. Truncation keeps one vector in one call and still cannot overflow
 * the window.
 *
 * Head, not tail or middle: the intent of a query — and the identity of a document — is at the
 * front. Truncating the tail loses the least.
 */
export function truncateToTokens(text: string, maxTokens: number): {text: string; truncated: boolean} {
  // Floor of 1 so a nonsense budget degrades to "a few characters" rather than throwing or
  // returning the whole string; callers pass embedLimits().maxTokens, which is clamped anyway.
  const budget = Math.max(1, Math.floor(maxTokens))
  if (countTokens(text) <= budget) return {text, truncated: false}

  const maxChars = Math.max(1, Math.floor(budget * CHARS_PER_TOKEN))
  let cut = text.slice(0, maxChars)
  // Prefer a whitespace boundary so the last word is not chopped in half, but only when that
  // boundary is near the end — otherwise a long unbroken token would collapse the budget.
  const lastSpace = cut.search(/\s\S*$/)
  if (lastSpace > Math.floor(maxChars * 0.8)) cut = cut.slice(0, lastSpace)
  return {text: cut.trimEnd(), truncated: true}
}

/**
 * Mean-pool a set of chunk vectors into one unit-length vector.
 *
 * Mean pooling is the honest choice here: it is order-insensitive and it keeps
 * every chunk contributing, which matters because a session checkpoint has no
 * meaningful ranking between its parts. Vectors are normalised after pooling
 * because the Qdrant collection declares cosine distance (see embedding.ts),
 * and an unnormalised mean silently changes the effective metric.
 */
export function poolVectors(vectors: number[][]): null | number[] {
  if (vectors.length === 0) return null
  const dim = vectors[0].length
  if (dim === 0) return null

  const pooled = Array.from<number>({length: dim}).fill(0)
  for (const vector of vectors) {
    if (vector.length !== dim) return null // mixed dimensions: refuse rather than corrupt
    for (let i = 0; i < dim; i += 1) pooled[i] += vector[i]
  }

  let magnitude = 0
  for (let i = 0; i < dim; i += 1) {
    pooled[i] /= vectors.length
    magnitude += pooled[i] * pooled[i]
  }

  magnitude = Math.sqrt(magnitude)
  if (magnitude === 0) return pooled
  for (let i = 0; i < dim; i += 1) pooled[i] /= magnitude
  return pooled
}
