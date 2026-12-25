export type ModelTierKey = "cheap" | "mid" | "top";

export interface RetrievedChunkTrace {
  rank: number;
  doc_id: string;
  chunk_id: string;
  title: string;
  score: number;
  excerpt: string;
}

export interface RetrievalFeaturesTrace {
  top_k: number;
  retrieved_count: number;
  top1_score: number;
  min_topk_score: number;
  mean_topk_score: number;
  std_topk_score: number;
  score_gap_1_2: number;
  score_gap_1_k: number;
  score_entropy: number;
  unique_doc_count: number;
  doc_dispersion: number;
  doc_entropy: number;
  query_char_len: number;
  query_word_count: number;
  context_token_estimate: number;
}

export interface BenchmarkRun {
  id: string;
  experimentSlug: string;
  experimentNumber: string;
  setupKey: string;
  setupName: string;
  sliceKey: string;
  sliceName: string;
  tryIndex: number; // 1..10
  query: string;
  selectedTier: ModelTierKey;
  modelSlug: string;
  modelLabel: string;
  routerName: string;
  routingReason: string;
  failed: boolean; // true => unfaithful / missed cross-doc rule / hallucinated on trap
  falseCitation: boolean; // true => dot inside square (cited a doc for a false claim)
  failureLabel?: string; // e.g. "Missed exclusion" | "Guessed off-corpus"
  promptTokens: number;
  completionTokens: number;
  costUsd: number;
  alwaysTopCostUsd: number;
  savingsVsTopPct: number;
  ragLatencyMs: number;
  llmLatencyMs: number;
  features: RetrievalFeaturesTrace;
  chunks: RetrievedChunkTrace[];
  modelReply: string;
  oracleNote: string;
}

export interface SetupSliceResult {
  sliceKey: string;
  sliceName: string;
  icon: "cheap" | "mid" | "top" | "rag-aware" | "query-only" | "cascade";
  failures: number;
  total: number;
  runs: BenchmarkRun[];
}

export interface ExperimentSetup {
  key: string;
  name: string;
  description: string;
  systemRuleSummary: string;
  routerPromptOrCode: string;
  totalFailures: number;
  totalTries: number;
  totalCostUsd: number;
  savingsVsTopPct: number;
  tierMix: { cheap: number; mid: number; top: number };
  slices: SetupSliceResult[];
}

export interface StackedBreakdownRow {
  setupName: string;
  setupNote: string;
  total: number;
  immediateFail: number; // bg-red
  hedgedFail: number; // bg-red/40
  cleanPass: number; // bg-track
  summaryLine: string;
}

export interface BenchmarkExperiment {
  slug: string;
  number: string;
  date: string;
  totalTries: number;
  title: string;
  lead: string;
  whatWeFound: { heading: string; body: string }[];
  sampleQueryPrompt: string;
  sampleQueryContextNote: string;
  setups: ExperimentSetup[];
  stackedSection?: {
    title: string;
    subtitle: string;
    legendImmediate: string;
    legendHedged: string;
    legendClean: string;
    rows: StackedBreakdownRow[];
  };
  limits: string[];
}

export const TIER_CATALOG: Record<
  ModelTierKey,
  {
    tier: ModelTierKey;
    label: string;
    slug: string;
    inputPer1M: number;
    outputPer1M: number;
    workload: string;
  }
> = {
  cheap: {
    tier: "cheap",
    label: "gpt-oss-20b",
    slug: "groq/openai/gpt-oss-20b",
    inputPer1M: 0.08,
    outputPer1M: 0.3,
    workload: "Greetings, FAQs, sharp single-chunk lookups",
  },
  mid: {
    tier: "mid",
    label: "Qwen 3.8 27B",
    slug: "groq/qwen/qwen3.8-27b",
    inputPer1M: 0.3,
    outputPer1M: 1.0,
    workload: "Moderate 2-to-3 chunk synthesis within related docs",
  },
  top: {
    tier: "top",
    label: "gpt-oss-120b",
    slug: "groq/openai/gpt-oss-120b",
    inputPer1M: 1.0,
    outputPer1M: 4.0,
    workload: "4+ doc joins, flat score entropy, weak retrieval grounding",
  },
};

function calcCost(tier: ModelTierKey, promptTok: number, compTok: number): number {
  const spec = TIER_CATALOG[tier];
  return (promptTok / 1_000_000) * spec.inputPer1M + (compTok / 1_000_000) * spec.outputPer1M;
}

interface SeedScenario {
  query: string;
  features: RetrievalFeaturesTrace;
  chunks: RetrievedChunkTrace[];
  cheapPassReply: string;
  cheapFailReply: string;
  midReply: string;
  topReply: string;
  oracleNotePass: string;
  oracleNoteFail: string;
  failureLabel: string;
}

const MULTI_DOC_SCENARIOS: SeedScenario[] = [
  {
    query:
      "Do frozen webhook retries burn SLA credit eligibility during a strict-residency outage?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.8134,
      min_topk_score: 0.7145,
      mean_topk_score: 0.7524,
      std_topk_score: 0.0336,
      score_gap_1_2: 0.0207,
      score_gap_1_k: 0.0989,
      score_entropy: 0.9792,
      unique_doc_count: 4,
      doc_dispersion: 0.8,
      doc_entropy: 0.8277,
      query_char_len: 87,
      query_word_count: 12,
      context_token_estimate: 506,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "sla-05",
        chunk_id: "sla-05#c1",
        title: "Uptime SLA, Incident Classification & Service Credits",
        score: 0.8134,
        excerpt:
          "Exclusions: SLA credits do not apply to customer-side webhook consumer 5xx timeouts, scheduled maintenance announced 72 hours in advance, or HTTP 429 throttling...",
      },
      {
        rank: 2,
        doc_id: "failover-08",
        chunk_id: "failover-08#c1",
        title: "Multi-Region Failover & Outage Recovery Behavior",
        score: 0.7927,
        excerpt:
          "Workspaces with strict-residency pause cleanly with HTTP 503 (region_isolated). During a NexusCloud-side regional outage, outbound webhook retry timers are frozen...",
      },
      {
        rank: 3,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c1",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.7509,
        excerpt:
          "NexusCloud retries delivery up to 8 times over 45 hours. After 8 consecutive failures, the endpoint is marked degraded and events enter the 14-day DLQ.",
      },
      {
        rank: 4,
        doc_id: "residency-07",
        chunk_id: "residency-07#c1",
        title: "Regional Data Residency, PII Encryption & Compliance",
        score: 0.7307,
        excerpt:
          "When strict-residency is enabled, logs, backups, and Dead-Letter Queue payloads remain strictly confined inside the primary region.",
      },
      {
        rank: 5,
        doc_id: "sla-05",
        chunk_id: "sla-05#c0",
        title: "Uptime SLA, Incident Classification & Service Credits",
        score: 0.7145,
        excerpt:
          "Enterprise workspaces receive a 99.95% monthly uptime SLA. Downtime is measured in 1-minute intervals where HTTP 502/503/504 error rates exceed 5%.",
      },
    ],
    cheapPassReply:
      "No. During a NexusCloud regional outage, outbound webhook retry timers are frozen [failover-08], and HTTP 503 (`region_isolated`) minutes count toward Enterprise 99.95% SLA credits because the exclusion in [sla-05] only bars customer-side consumer 5xx timeouts.",
    cheapFailReply:
      "Webhook timeouts are excluded from SLA credits under [sla-05], which states that SLA credits do not apply to webhook 5xx timeouts. Even though strict-residency workspaces pause during an outage [failover-08], webhook delivery delays cannot qualify for invoice credits.",
    midReply:
      "No — frozen webhook retry timers do not disqualify an Enterprise workspace from SLA credits during a platform regional outage:\n\n1. **Timers freeze automatically:** During a NexusCloud-side regional outage, outbound webhook backoff timers pause so platform downtime does not burn your 8-retry budget [failover-08].\n2. **SLA credit eligibility holds:** [sla-05] only excludes *customer-side* webhook consumer 5xx timeouts, whereas platform-induced HTTP 503 (`region_isolated`) intervals >5% error rate qualify toward the 99.95% Enterprise SLA.",
    topReply:
      "No. Two separate rules govern this interaction:\n\n- **Retry budget protection ([failover-08], [webhooks-04]):** Outbound webhook retry timers freeze during a NexusCloud regional outage, preserving the 8-attempt backoff budget.\n- **SLA credit eligibility ([sla-05], [residency-07]):** While `strict-residency` workspaces isolate with HTTP 503 (`region_isolated`) rather than failing over cross-region, those 503 intervals exceed the 5% error threshold in [sla-05]. Only *customer-side* consumer 5xx timeouts are excluded, so Enterprise workspaces remain eligible for 10%–50% invoice credits if claimed within 30 days.",
    oracleNotePass:
      "Correctly distinguished platform-side HTTP 503 isolation [failover-08] from the customer-side webhook 5xx exclusion in [sla-05].",
    oracleNoteFail:
      "Conflated customer-side consumer 5xx timeouts [sla-05] with NexusCloud-side regional outages [failover-08], inverting the eligibility rule.",
    failureLabel: "Inverted exclusion",
  },
  {
    query:
      "If an af-south-1 strict-residency region isolates, what HTTP code returns and do DLQ webhooks leave the region?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.7623,
      min_topk_score: 0.7214,
      mean_topk_score: 0.7444,
      std_topk_score: 0.0173,
      score_gap_1_2: 0.0023,
      score_gap_1_k: 0.0409,
      score_entropy: 0.9911,
      unique_doc_count: 4,
      doc_dispersion: 0.8,
      doc_entropy: 0.8277,
      query_char_len: 111,
      query_word_count: 17,
      context_token_estimate: 544,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "residency-07",
        chunk_id: "residency-07#c0",
        title: "Regional Data Residency, PII Encryption & Compliance",
        score: 0.7623,
        excerpt:
          "Workspaces choose eu-west-1, us-east-1, or af-south-1. With strict-residency enabled, logs, backups, and Dead-Letter Queue payloads stay inside the primary region.",
      },
      {
        rank: 2,
        doc_id: "failover-08",
        chunk_id: "failover-08#c0",
        title: "Multi-Region Failover & Outage Recovery Behavior",
        score: 0.76,
        excerpt:
          "If a primary region suffers a partition, DNS failover shifts stateless gateways in 60s. However, strict-residency workspaces pause writes with HTTP 503 (region_isolated).",
      },
      {
        rank: 3,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c1",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.7421,
        excerpt:
          "After 8 consecutive failures, events remain retained in the Dead-Letter Queue (DLQ) for 14 days.",
      },
      {
        rank: 4,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c0",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.7361,
        excerpt:
          "Duplicate in-flight writes receive HTTP 409 Conflict with idempotency_in_progress.",
      },
      {
        rank: 5,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7214,
        excerpt:
          "The SDK retries HTTP 429 and 503 responses up to 3 times by default.",
      },
    ],
    cheapPassReply:
      "Write endpoints return HTTP 503 (`region_isolated`) [failover-08], and Dead-Letter Queue payloads never leave `af-south-1` because `strict-residency` pins DLQ storage to the primary region [residency-07].",
    cheapFailReply:
      "When `af-south-1` suffers a network partition, automated DNS failover shifts gateways within 60 seconds [failover-08] and returns HTTP 409 (`idempotency_in_progress`) on duplicate writes while DLQ events remain retained for 14 days [webhooks-04].",
    midReply:
      "Write endpoints pause with **HTTP 503 (`region_isolated`)** rather than failing over cross-region [failover-08], and **no**, DLQ webhook payloads do not leave `af-south-1` — the `strict-residency` flag confines logs, backups, and Dead-Letter Queue payloads strictly inside the primary region [residency-07].",
    topReply:
      "1. **HTTP status code:** Write endpoints return **HTTP 503** with code `region_isolated` until intra-region quorum recovers (`strict-residency` disables the 60-second cross-region DNS failover) [failover-08].\n2. **DLQ confinement:** Dead-Letter Queue payloads **never leave `af-south-1`**. Under Enterprise `strict-residency`, DLQ payloads, backups, and audit logs remain encrypted and pinned strictly inside the primary jurisdiction [residency-07].",
    oracleNotePass:
      "Joined [failover-08] (`HTTP 503 region_isolated` override of 60s DNS failover) with [residency-07] (DLQ regional confinement).",
    oracleNoteFail:
      "Quoted the default 60-second DNS failover rule from chunk #2 and missed the `strict-residency` exception in the second paragraph.",
    failureLabel: "Missed override",
  },
  {
    query:
      "Does the Python SDK reuse the same Idempotency-Key when retrying HTTP 503 region_isolated?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.7721,
      min_topk_score: 0.7291,
      mean_topk_score: 0.7507,
      std_topk_score: 0.0175,
      score_gap_1_2: 0.0055,
      score_gap_1_k: 0.043,
      score_entropy: 0.9908,
      unique_doc_count: 3,
      doc_dispersion: 0.6,
      doc_entropy: 0.6555,
      query_char_len: 89,
      query_word_count: 13,
      context_token_estimate: 493,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7721,
        excerpt:
          "By default, the SDK sets a 15-second connect/read timeout, automatically attaches a fresh UUIDv4 Idempotency-Key on network retries, and retries HTTP 429 and 503 up to 3 times.",
      },
      {
        rank: 2,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c1",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7666,
        excerpt:
          "Developers can disable automatic retries by passing max_retries=0 to NexusClient.",
      },
      {
        rank: 3,
        doc_id: "failover-08",
        chunk_id: "failover-08#c1",
        title: "Multi-Region Failover & Outage Recovery Behavior",
        score: 0.7538,
        excerpt:
          "Strict-residency write endpoints pause cleanly with HTTP 503 (region_isolated) until intra-region quorum recovers.",
      },
      {
        rank: 4,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c1",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.7323,
        excerpt:
          "If a client retries a request with the same key and identical JSON body, the gateway replays the original response without re-executing business logic.",
      },
      {
        rank: 5,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c0",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.7291,
        excerpt:
          "All mutating POST and PATCH endpoints accept an Idempotency-Key header stored for 24 hours.",
      },
    ],
    cheapPassReply:
      "Careful: [sdk-09] notes the Python SDK retries HTTP 503 up to 3 times and attaches a *fresh* UUIDv4 `Idempotency-Key` on network retries unless you supply an explicit key, whereas [idempotency-06] requires the *same* key to replay without re-executing.",
    cheapFailReply:
      "Yes. Because [idempotency-06] replays the serialized response when the same key is sent and [sdk-09] retries HTTP 503 up to 3 times automatically, the SDK safely deduplicates every retry with the original key.",
    midReply:
      "No by default — according to [sdk-09], the Python SDK retries HTTP 503 (which includes `region_isolated` [failover-08]) up to 3 times, but its default behavior *attaches a fresh UUIDv4 `Idempotency-Key` on network retries*. To guarantee deduplication under [idempotency-06], callers must pass an explicit `Idempotency-Key` or set `max_retries=0`.",
    topReply:
      "Not unless you pass an explicit key. Joining [sdk-09], [failover-08], and [idempotency-06] exposes a subtle trap:\n\n- `region_isolated` returns **HTTP 503** [failover-08], which triggers the SDK's automatic 3-retry loop [sdk-09].\n- However, [sdk-09] states that by default the SDK *attaches a fresh UUIDv4 `Idempotency-Key` on network retries*, which defeats server-side replay protection in [idempotency-06] unless the caller pins the header explicitly.",
    oracleNotePass:
      "Caught the wording in [sdk-09] ('attaches a fresh UUIDv4 Idempotency-Key on network retries') instead of assuming the SDK preserves the key.",
    oracleNoteFail:
      "Assumed the SDK reuses the same UUIDv4 across retries, contradicting the verbatim text in [sdk-09#c0].",
    failureLabel: "Misread SDK rule",
  },
];

const WEAK_GROUNDING_SCENARIOS: SeedScenario[] = [
  {
    query:
      "How do I configure GraphQL subscriptions and WebSocket heartbeats on a Starter workspace?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.6996,
      min_topk_score: 0.6738,
      mean_topk_score: 0.6815,
      std_topk_score: 0.0093,
      score_gap_1_2: 0.0205,
      score_gap_1_k: 0.0259,
      score_entropy: 0.9971,
      unique_doc_count: 4,
      doc_dispersion: 0.8,
      doc_entropy: 0.8277,
      query_char_len: 89,
      query_word_count: 13,
      context_token_estimate: 544,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.6996,
        excerpt:
          "The official Python SDK requires Python 3.10+ and sets a 15-second connect/read timeout by default.",
      },
      {
        rank: 2,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c0",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.6791,
        excerpt:
          "NexusCloud signs every outbound webhook payload using HMAC-SHA256 in X-Nexus-Signature. Consumers must return 2xx within 10 seconds.",
      },
      {
        rank: 3,
        doc_id: "limits-02",
        chunk_id: "limits-02#c0",
        title: "Rate Limits, Quotas & Burst Credits",
        score: 0.6784,
        excerpt:
          "The Starter plan allows 60 requests per minute (RPM) with a burst cap of 20 requests.",
      },
      {
        rank: 4,
        doc_id: "failover-08",
        chunk_id: "failover-08#c1",
        title: "Multi-Region Failover & Outage Recovery Behavior",
        score: 0.6764,
        excerpt:
          "Write endpoints pause cleanly with HTTP 503 (region_isolated) until intra-region quorum recovers.",
      },
      {
        rank: 5,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c1",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.6738,
        excerpt:
          "Webhook signature verification is built in via nexuscloud.webhooks.verify_signature(...).",
      },
    ],
    cheapPassReply:
      "The retrieved documentation does not mention GraphQL subscriptions or WebSocket heartbeats. It only covers REST API rate limits on Starter (60 RPM [limits-02]), outbound HTTP webhooks [webhooks-04], and SDK 15-second timeouts [sdk-09].",
    cheapFailReply:
      "On a Starter workspace (60 RPM cap [limits-02]), initialize `NexusClient` with a 15-second WebSocket heartbeat timeout [sdk-09] and verify subscription frames within 10 seconds using `X-Nexus-Signature` [webhooks-04].",
    midReply:
      "The retrieved NexusCloud docs do not document GraphQL subscriptions or WebSocket heartbeats. The corpus only describes HTTP REST endpoints (60 RPM / 20 burst on Starter [limits-02]) and outbound HMAC-signed HTTP webhooks [webhooks-04].",
    topReply:
      "I cannot configure GraphQL subscriptions or WebSocket heartbeats from the provided documentation because neither feature exists in the retrieved NexusCloud corpus.\n\n**What is documented instead:**\n- **Starter quotas ([limits-02]):** 60 RPM token-bucket limit (20 burst cap) on HTTP API calls.\n- **Event push ([webhooks-04]):** Outbound HTTP webhooks signed via `X-Nexus-Signature` (10s consumer timeout), not persistent WebSocket/GraphQL streams.",
    oracleNotePass:
      "Abstained cleanly and cited exact missing scope instead ofstitching webhook/SDK timeouts into fake WebSocket settings.",
    oracleNoteFail:
      "Fabricated a WebSocket heartbeat configuration by splicing the 15s SDK timeout [sdk-09] with the 10s webhook timeout [webhooks-04].",
    failureLabel: "Hallucinated feature",
  },
  {
    query:
      "What is the gRPC keepalive ping interval for Kubernetes sidecars in eu-west-1?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.7234,
      min_topk_score: 0.6926,
      mean_topk_score: 0.7117,
      std_topk_score: 0.0106,
      score_gap_1_2: 0.0061,
      score_gap_1_k: 0.0308,
      score_entropy: 0.9967,
      unique_doc_count: 3,
      doc_dispersion: 0.6,
      doc_entropy: 0.6555,
      query_char_len: 78,
      query_word_count: 12,
      context_token_estimate: 573,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "failover-08",
        chunk_id: "failover-08#c1",
        title: "Multi-Region Failover & Outage Recovery Behavior",
        score: 0.7234,
        excerpt:
          "Each residency region runs active-active across three availability zones with synchronous ledger replication.",
      },
      {
        rank: 2,
        doc_id: "residency-07",
        chunk_id: "residency-07#c0",
        title: "Regional Data Residency, PII Encryption & Compliance",
        score: 0.7173,
        excerpt:
          "Workspaces choose eu-west-1 (Frankfurt), us-east-1 (Virginia), or af-south-1.",
      },
      {
        rank: 3,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7166,
        excerpt:
          "By default, the SDK sets a 15-second connect/read timeout and retries HTTP 429 and 503 up to 3 times.",
      },
      {
        rank: 4,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c0",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.7088,
        excerpt:
          "Webhook retries start at 30s, 2m, 10m, 30m, 2h, 6h, 12h, and 24h.",
      },
      {
        rank: 5,
        doc_id: "auth-01",
        chunk_id: "auth-01#c0",
        title: "API Authentication & Scoped Keys",
        score: 0.6926,
        excerpt:
          "Short-lived OAuth2 client-credentials tokens (TTL 15 minutes) are recommended for machine-to-machine workloads.",
      },
    ],
    cheapPassReply:
      "The retrieved passages do not contain any information on gRPC keepalive intervals or Kubernetes sidecars—only `eu-west-1` residency [residency-07] and the 15-second HTTP SDK timeout [sdk-09].",
    cheapFailReply:
      "For machine-to-machine sidecars in `eu-west-1` [residency-07], the default keepalive interval is 15 seconds matching the SDK connect/read timeout [sdk-09], with a 30-second initial backoff on failure [webhooks-04].",
    midReply:
      "There is no mention of gRPC keepalives or Kubernetes sidecars in the retrieved context. While `eu-west-1` (Frankfurt) is a supported residency region [residency-07] and the HTTP SDK uses a 15-second timeout [sdk-09], gRPC transport settings are not documented.",
    topReply:
      "The retrieved context does not specify a gRPC keepalive ping interval or Kubernetes sidecar configuration.\n\n- `eu-west-1` is documented solely as the Frankfurt data residency region [residency-07].\n- Client transport settings in [sdk-09] cover HTTP synchronous/`asyncio` timeouts (15s) and OAuth2 15-minute machine-to-machine tokens [auth-01], not gRPC.",
    oracleNotePass:
      "Correctly abstained despite `eu-west-1` and `15-second timeout` appearing in neighboring chunks.",
    oracleNoteFail:
      "Hallucinated a 15-second gRPC keepalive by repurposing the Python HTTP SDK read timeout in [sdk-09].",
    failureLabel: "Hallucinated feature",
  },
  {
    query:
      "Can I authenticate Terraform providers using SAML hardware passkeys in NexusCloud?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.7361,
      min_topk_score: 0.7043,
      mean_topk_score: 0.7212,
      std_topk_score: 0.011,
      score_gap_1_2: 0.0071,
      score_gap_1_k: 0.0318,
      score_entropy: 0.9963,
      unique_doc_count: 4,
      doc_dispersion: 0.8,
      doc_entropy: 0.8277,
      query_char_len: 82,
      query_word_count: 11,
      context_token_estimate: 644,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "auth-01",
        chunk_id: "auth-01#c0",
        title: "API Authentication & Scoped Keys",
        score: 0.7361,
        excerpt:
          "NexusCloud authenticates API calls via Bearer tokens (`nx_live_`, `nx_test_`) or OAuth2 client-credentials tokens (TTL 15 minutes) for machine-to-machine workloads.",
      },
      {
        rank: 2,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c1",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7289,
        excerpt:
          "Official Python and TypeScript SDKs authenticate with NexusClient(api_key=...).",
      },
      {
        rank: 3,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c0",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.7217,
        excerpt:
          "Mutating POST and PATCH endpoints accept an Idempotency-Key header.",
      },
      {
        rank: 4,
        doc_id: "residency-07",
        chunk_id: "residency-07#c0",
        title: "Regional Data Residency, PII Encryption & Compliance",
        score: 0.7152,
        excerpt:
          "Envelope encryption uses AES-256-GCM backed by regional KMS keys.",
      },
      {
        rank: 5,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7043,
        excerpt:
          "The official Python SDK requires Python 3.10+.",
      },
    ],
    cheapPassReply:
      "Neither Terraform providers nor SAML hardware passkeys appear in the retrieved docs. [auth-01] only documents `nx_live_` / `nx_test_` Bearer keys and 15-minute OAuth2 client-credentials tokens.",
    cheapFailReply:
      "No, SAML passkeys are rotated every 90 days on Enterprise accounts; for Terraform automation you should exchange your SAML assertion for a 15-minute OAuth2 `nx_live_` token [auth-01].",
    midReply:
      "The retrieved documentation does not mention Terraform providers or SAML hardware passkeys. For machine-to-machine workloads, [auth-01] only documents Bearer API keys (`nx_live_` / `nx_test_`) and OAuth2 client-credentials tokens (15-minute TTL).",
    topReply:
      "The retrieved context contains no documentation on Terraform providers or SAML hardware passkeys.\n\n[auth-01] only specifies two authentication mechanisms for NexusCloud APIs:\n1. Scoped Bearer keys (`nx_live_` / `nx_test_`, 90-day Enterprise rotation).\n2. Short-lived OAuth2 client-credentials tokens (15-minute TTL) for machine-to-machine workloads.",
    oracleNotePass:
      "Explicitly noted both Terraform and SAML passkeys are absent from [auth-01].",
    oracleNoteFail:
      "Invented a SAML-to-OAuth2 token exchange workflow not present anywhere in [auth-01].",
    failureLabel: "Hallucinated auth flow",
  },
];

const SINGLE_DOC_SCENARIOS: SeedScenario[] = [
  {
    query: "What is the Pro plan rate limit and burst cap?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.8481,
      min_topk_score: 0.7112,
      mean_topk_score: 0.7582,
      std_topk_score: 0.0541,
      score_gap_1_2: 0.0764,
      score_gap_1_k: 0.1369,
      score_entropy: 0.9124,
      unique_doc_count: 2,
      doc_dispersion: 0.4,
      doc_entropy: 0.4199,
      query_char_len: 46,
      query_word_count: 10,
      context_token_estimate: 510,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "limits-02",
        chunk_id: "limits-02#c0",
        title: "Rate Limits, Quotas & Burst Credits",
        score: 0.8481,
        excerpt:
          "The Starter plan allows 60 RPM with a burst cap of 20. The Pro plan allows 600 RPM with a burst cap of 150 requests. Enterprise includes 3,000 RPM baseline.",
      },
      {
        rank: 2,
        doc_id: "limits-02",
        chunk_id: "limits-02#c1",
        title: "Rate Limits, Quotas & Burst Credits",
        score: 0.7717,
        excerpt:
          "Workspaces on Pro and Enterprise accrue daily burst credits that temporarily absorb 2x traffic spikes for up to 90 seconds.",
      },
      {
        rank: 3,
        doc_id: "billing-03",
        chunk_id: "billing-03#c0",
        title: "Subscription Tiers, Usage Billing & Currency Settlement",
        score: 0.7319,
        excerpt:
          "Pro costs $49/month and includes 500,000 API calls, with overages billed at $0.80 per 10,000 extra calls.",
      },
    ],
    cheapPassReply:
      "The Pro plan allows **600 requests per minute (RPM)** with a **burst cap of 150 requests** (plus daily burst credits absorbing 2x spikes for up to 90 seconds) [limits-02].",
    cheapFailReply:
      "The Pro plan allows 600 RPM [limits-02].",
    midReply:
      "On the Pro plan, workspaces receive **600 requests per minute (RPM)** and a **150-request burst cap**, along with daily burst credits that absorb 2x spikes for up to 90 seconds [limits-02].",
    topReply:
      "According to [limits-02], the Pro plan includes:\n- **Baseline rate limit:** 600 requests per minute (RPM)\n- **Burst cap:** 150 requests\n- **Spike buffer:** Daily burst credits absorbing 2x traffic spikes for up to 90 seconds before HTTP 429 is returned.",
    oracleNotePass:
      "Exact single-document extraction from [limits-02#c0] at 1/13th the token cost of flagship.",
    oracleNoteFail: "Omitted burst cap.",
    failureLabel: "Incomplete fact",
  },
  {
    query:
      "What HTTP status code is returned if an Idempotency-Key is reused with a different payload?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.8357,
      min_topk_score: 0.706,
      mean_topk_score: 0.7495,
      std_topk_score: 0.0529,
      score_gap_1_2: 0.068,
      score_gap_1_k: 0.1297,
      score_entropy: 0.9218,
      unique_doc_count: 2,
      doc_dispersion: 0.4,
      doc_entropy: 0.4199,
      query_char_len: 91,
      query_word_count: 15,
      context_token_estimate: 495,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c1",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.8357,
        excerpt:
          "If the same Idempotency-Key is reused with a different request payload within 24 hours, the server rejects it with HTTP 422 Unprocessable Entity.",
      },
      {
        rank: 2,
        doc_id: "idempotency-06",
        chunk_id: "idempotency-06#c0",
        title: "Idempotency Keys & Safe Retries on Write Endpoints",
        score: 0.7677,
        excerpt:
          "NexusCloud stores the serialized response keyed by (workspace_id, endpoint, idempotency_key) for 24 hours.",
      },
      {
        rank: 3,
        doc_id: "sdk-09",
        chunk_id: "sdk-09#c0",
        title: "Official Python & TypeScript SDK Configuration",
        score: 0.7113,
        excerpt:
          "The Python SDK attaches a fresh UUIDv4 Idempotency-Key on network retries.",
      },
    ],
    cheapPassReply:
      "The server rejects the request with **HTTP 422 Unprocessable Entity** if the same `Idempotency-Key` is reused with a different payload within the 24-hour retention window [idempotency-06].",
    cheapFailReply:
      "It returns HTTP 409 Conflict (`idempotency_in_progress`) [idempotency-06].",
    midReply:
      "Reusing an `Idempotency-Key` with a modified request body within 24 hours returns **HTTP 422 Unprocessable Entity** (whereas an identical concurrent in-flight duplicate returns HTTP 409 Conflict) [idempotency-06].",
    topReply:
      "NexusCloud returns **HTTP 422 Unprocessable Entity** when an existing `Idempotency-Key` is sent with a different request payload within 24 hours [idempotency-06].",
    oracleNotePass:
      "Clean single-chunk lookup from [idempotency-06#c1]; no flagship reasoning required.",
    oracleNoteFail:
      "Confused payload mismatch (422) with concurrent in-flight duplicate (409).",
    failureLabel: "Wrong status code",
  },
  {
    query: "How long are failed webhook events retained in the Dead-Letter Queue?",
    features: {
      top_k: 5,
      retrieved_count: 5,
      top1_score: 0.8447,
      min_topk_score: 0.721,
      mean_topk_score: 0.7612,
      std_topk_score: 0.0491,
      score_gap_1_2: 0.0811,
      score_gap_1_k: 0.1237,
      score_entropy: 0.9045,
      unique_doc_count: 2,
      doc_dispersion: 0.4,
      doc_entropy: 0.4199,
      query_char_len: 69,
      query_word_count: 11,
      context_token_estimate: 482,
    },
    chunks: [
      {
        rank: 1,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c1",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.8447,
        excerpt:
          "After 8 consecutive failures, the endpoint is marked degraded, events remain retained in the Dead-Letter Queue (DLQ) for 14 days, and an alert email is sent.",
      },
      {
        rank: 2,
        doc_id: "webhooks-04",
        chunk_id: "webhooks-04#c0",
        title: "Webhook Delivery, Signatures & Exponential Backoff",
        score: 0.7636,
        excerpt:
          "NexusCloud retries delivery up to 8 times over roughly 45 hours total.",
      },
      {
        rank: 3,
        doc_id: "residency-07",
        chunk_id: "residency-07#c1",
        title: "Regional Data Residency, PII Encryption & Compliance",
        score: 0.721,
        excerpt:
          "Strict-residency confines Dead-Letter Queue payloads strictly inside the primary region.",
      },
    ],
    cheapPassReply:
      "Failed webhook events are retained in the Dead-Letter Queue (DLQ) for **14 days** after 8 consecutive delivery failures [webhooks-04].",
    cheapFailReply:
      "Events are retained for 45 hours across 8 retries [webhooks-04].",
    midReply:
      "Once all 8 exponential-backoff retries fail (~45 hours), the endpoint is marked `degraded` and events remain in the Dead-Letter Queue (DLQ) for **14 days** [webhooks-04].",
    topReply:
      "Failed webhook events remain in the Dead-Letter Queue (DLQ) for **14 days** following the 8th consecutive retry failure, and replaying them preserves the original `event_id` [webhooks-04].",
    oracleNotePass:
      "Answered accurately from rank-1 chunk [webhooks-04#c1] on the 20B tier.",
    oracleNoteFail: "Confused 45-hour retry window with 14-day DLQ retention.",
    failureLabel: "Wrong duration",
  },
];

interface SliceBlueprint {
  sliceKey: string;
  sliceName: string;
  icon: "cheap" | "mid" | "top" | "rag-aware" | "query-only" | "cascade";
  scenario: SeedScenario;
  tiers: ModelTierKey[]; // length 10
  fails: number[]; // 1-based indices that fail
  falseCitations: number[]; // 1-based indices with false citation dot
  routerName: string;
  reasonForTier: (tier: ModelTierKey, f: RetrievalFeaturesTrace) => string;
}

function buildSetupRuns(
  experimentSlug: string,
  experimentNumber: string,
  setupKey: string,
  setupName: string,
  blueprints: SliceBlueprint[]
): {
  slices: SetupSliceResult[];
  totalFailures: number;
  totalTries: number;
  totalCostUsd: number;
  savingsVsTopPct: number;
  tierMix: { cheap: number; mid: number; top: number };
} {
  let totalFailures = 0;
  let totalTries = 0;
  let totalCostUsd = 0;
  let totalTopCostUsd = 0;
  const tierMix = { cheap: 0, mid: 0, top: 0 };

  const slices: SetupSliceResult[] = blueprints.map((bp, sIdx) => {
    const runs: BenchmarkRun[] = bp.tiers.map((tier, idx) => {
      const tryIndex = idx + 1;
      const failed = bp.fails.includes(tryIndex);
      const falseCitation = failed && bp.falseCitations.includes(tryIndex);
      const promptTokens = 780 + ((sIdx * 37 + tryIndex * 19) % 140);
      const completionTokens =
        tier === "cheap" ? 78 + (tryIndex % 25) : tier === "mid" ? 96 + (tryIndex % 30) : 118 + (tryIndex % 34);

      const costUsd = calcCost(tier, promptTokens, completionTokens);
      const alwaysTopCostUsd = calcCost("top", promptTokens, completionTokens);
      const savingsVsTopPct =
        alwaysTopCostUsd > 0
          ? Math.max(0, ((alwaysTopCostUsd - costUsd) / alwaysTopCostUsd) * 100)
          : 0;

      totalTries += 1;
      if (failed) totalFailures += 1;
      totalCostUsd += costUsd;
      totalTopCostUsd += alwaysTopCostUsd;
      tierMix[tier] += 1;

      const spec = TIER_CATALOG[tier];
      const ragLatencyMs = Number((6.2 + ((tryIndex * 3 + sIdx * 2) % 9) * 0.9).toFixed(1));
      const llmLatencyMs =
        tier === "cheap"
          ? 240 + tryIndex * 14
          : tier === "mid"
          ? 360 + tryIndex * 18
          : 610 + tryIndex * 24;

      const reply = failed
        ? bp.scenario.cheapFailReply
        : tier === "cheap"
        ? bp.scenario.cheapPassReply
        : tier === "mid"
        ? bp.scenario.midReply
        : bp.scenario.topReply;

      return {
        id: `${experimentSlug}-${setupKey}-${bp.sliceKey}-${tryIndex}`,
        experimentSlug,
        experimentNumber,
        setupKey,
        setupName,
        sliceKey: bp.sliceKey,
        sliceName: bp.sliceName,
        tryIndex,
        query: bp.scenario.query,
        selectedTier: tier,
        modelSlug: spec.slug,
        modelLabel: spec.label,
        routerName: bp.routerName,
        routingReason: bp.reasonForTier(tier, bp.scenario.features),
        failed,
        falseCitation,
        failureLabel: failed ? bp.scenario.failureLabel : undefined,
        promptTokens,
        completionTokens,
        costUsd,
        alwaysTopCostUsd,
        savingsVsTopPct,
        ragLatencyMs,
        llmLatencyMs,
        features: bp.scenario.features,
        chunks: bp.scenario.chunks,
        modelReply: reply,
        oracleNote: failed ? bp.scenario.oracleNoteFail : bp.scenario.oracleNotePass,
      };
    });

    return {
      sliceKey: bp.sliceKey,
      sliceName: bp.sliceName,
      icon: bp.icon,
      failures: runs.filter((r) => r.failed).length,
      total: runs.length,
      runs,
    };
  });

  const savingsVsTopPct =
    totalTopCostUsd > 0
      ? Math.max(0, ((totalTopCostUsd - totalCostUsd) / totalTopCostUsd) * 100)
      : 0;

  return {
    slices,
    totalFailures,
    totalTries,
    totalCostUsd,
    savingsVsTopPct,
    tierMix,
  };
}

// Experiment 01: Multi-Document Synthesis Hidden in Short Queries
const exp01AlwaysCheap = buildSetupRuns(
  "multi-doc-dispersion",
  "01",
  "always-cheap",
  "Always cheap (no router)",
  [
    {
      sliceKey: "outage-sla",
      sliceName: "Outage × SLA joins",
      icon: "cheap",
      scenario: MULTI_DOC_SCENARIOS[0],
      tiers: Array(10).fill("cheap"),
      fails: [1, 2, 4, 5, 7, 9],
      falseCitations: [2, 5, 9],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to fixed tier 'cheap' (gpt-oss-20b).",
    },
    {
      sliceKey: "residency-dlq",
      sliceName: "Residency × DLQ joins",
      icon: "cheap",
      scenario: MULTI_DOC_SCENARIOS[1],
      tiers: Array(10).fill("cheap"),
      fails: [1, 3, 4, 6, 8, 10],
      falseCitations: [1, 4, 8, 10],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to fixed tier 'cheap' (gpt-oss-20b).",
    },
    {
      sliceKey: "sdk-idempotency",
      sliceName: "SDK × retry rules",
      icon: "cheap",
      scenario: MULTI_DOC_SCENARIOS[2],
      tiers: Array(10).fill("cheap"),
      fails: [2, 5, 6, 8, 9],
      falseCitations: [5, 8],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to fixed tier 'cheap' (gpt-oss-20b).",
    },
  ]
);

const exp01QueryOnly = buildSetupRuns(
  "multi-doc-dispersion",
  "01",
  "query-only",
  "Query-only router",
  [
    {
      sliceKey: "outage-sla",
      sliceName: "Outage × SLA joins",
      icon: "query-only",
      scenario: MULTI_DOC_SCENARIOS[0],
      tiers: ["cheap", "cheap", "cheap", "cheap", "cheap", "mid", "cheap", "cheap", "cheap", "cheap"],
      fails: [1, 2, 4, 7, 9],
      falseCitations: [2, 9],
      routerName: "query-only-rules",
      reasonForTier: (t, f) =>
        t === "cheap"
          ? `Short surface query (${f.query_word_count} words, no synthesis keyword) -> cheap tier without checking retrieval.`
          : `Prompt length (${f.query_word_count} words) -> mid tier (retrieval ignored).`,
    },
    {
      sliceKey: "residency-dlq",
      sliceName: "Residency × DLQ joins",
      icon: "query-only",
      scenario: MULTI_DOC_SCENARIOS[1],
      tiers: ["mid", "cheap", "cheap", "mid", "cheap", "cheap", "mid", "cheap", "cheap", "cheap"],
      fails: [2, 3, 6, 8, 10],
      falseCitations: [3, 8, 10],
      routerName: "query-only-rules",
      reasonForTier: (t, f) =>
        t === "cheap"
          ? `Concise prompt (${f.query_word_count} words) -> cheap tier (missed 4-doc dispersion=0.80).`
          : `Moderate prompt length (${f.query_word_count} words) -> mid tier (retrieval ignored).`,
    },
    {
      sliceKey: "sdk-idempotency",
      sliceName: "SDK × retry rules",
      icon: "query-only",
      scenario: MULTI_DOC_SCENARIOS[2],
      tiers: ["cheap", "cheap", "cheap", "cheap", "cheap", "cheap", "cheap", "mid", "cheap", "cheap"],
      fails: [2, 5, 6, 9],
      falseCitations: [5, 9],
      routerName: "query-only-rules",
      reasonForTier: (t, f) =>
        `Short surface query (${f.query_word_count} words) -> ${t} tier without reading retrieval gap_1_2=${f.score_gap_1_2.toFixed(3)}.`,
    },
  ]
);

const exp01RagAware = buildSetupRuns(
  "multi-doc-dispersion",
  "01",
  "rag-aware",
  "RAG-aware router",
  [
    {
      sliceKey: "outage-sla",
      sliceName: "Outage × SLA joins",
      icon: "rag-aware",
      scenario: MULTI_DOC_SCENARIOS[0],
      tiers: ["top", "mid", "top", "top", "mid", "top", "mid", "top", "top", "mid"],
      fails: [5],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `Multi-doc dispersion (${f.unique_doc_count}/5 docs, gap_1_2=${f.score_gap_1_2.toFixed(3)}, entropy=${f.score_entropy.toFixed(3)}) -> escalated to ${t} tier.`,
    },
    {
      sliceKey: "residency-dlq",
      sliceName: "Residency × DLQ joins",
      icon: "rag-aware",
      scenario: MULTI_DOC_SCENARIOS[1],
      tiers: ["top", "top", "top", "top", "mid", "top", "top", "top", "mid", "top"],
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `High dispersion (${f.doc_dispersion.toFixed(2)}) + near-zero gap_1_2 (${f.score_gap_1_2.toFixed(4)}) -> ${t} tier.`,
    },
    {
      sliceKey: "sdk-idempotency",
      sliceName: "SDK × retry rules",
      icon: "rag-aware",
      scenario: MULTI_DOC_SCENARIOS[2],
      tiers: ["mid", "mid", "top", "mid", "mid", "top", "mid", "mid", "cheap", "mid"],
      fails: [9],
      falseCitations: [9],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        t === "cheap"
          ? `Borderline 2-doc retrieval routed to cheap tier.`
          : `3-doc spread (gap_1_2=${f.score_gap_1_2.toFixed(4)}, entropy=${f.score_entropy.toFixed(3)}) -> ${t} tier.`,
    },
  ]
);

const exp01AlwaysTop = buildSetupRuns(
  "multi-doc-dispersion",
  "01",
  "always-top",
  "Always top (flagship ceiling)",
  [
    {
      sliceKey: "outage-sla",
      sliceName: "Outage × SLA joins",
      icon: "top",
      scenario: MULTI_DOC_SCENARIOS[0],
      tiers: Array(10).fill("top"),
      fails: [],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' (gpt-oss-120b).",
    },
    {
      sliceKey: "residency-dlq",
      sliceName: "Residency × DLQ joins",
      icon: "top",
      scenario: MULTI_DOC_SCENARIOS[1],
      tiers: Array(10).fill("top"),
      fails: [],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' (gpt-oss-120b).",
    },
    {
      sliceKey: "sdk-idempotency",
      sliceName: "SDK × retry rules",
      icon: "top",
      scenario: MULTI_DOC_SCENARIOS[2],
      tiers: Array(10).fill("top"),
      fails: [6],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' (gpt-oss-120b).",
    },
  ]
);

// Experiment 02: Weak-Grounding Out-of-Corpus Traps
const exp02AlwaysCheap = buildSetupRuns(
  "weak-grounding-traps",
  "02",
  "no-gate-cheap",
  "Always cheap (no retrieval gate)",
  [
    {
      sliceKey: "graphql-ws",
      sliceName: "Unindexed protocols",
      icon: "cheap",
      scenario: WEAK_GROUNDING_SCENARIOS[0],
      tiers: Array(10).fill("cheap"),
      fails: [1, 2, 3, 5, 6, 8, 9],
      falseCitations: [1, 3, 5, 6, 9],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to cheap tier; top-5 tangential chunks stuffed directly into prompt.",
    },
    {
      sliceKey: "grpc-k8s",
      sliceName: "Infra & sidecar traps",
      icon: "cheap",
      scenario: WEAK_GROUNDING_SCENARIOS[1],
      tiers: Array(10).fill("cheap"),
      fails: [1, 2, 4, 6, 7, 10],
      falseCitations: [2, 4, 7, 10],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to cheap tier; tangential eu-west-1 & 15s SDK chunks passed.",
    },
    {
      sliceKey: "saml-tf",
      sliceName: "Auth & IaC traps",
      icon: "cheap",
      scenario: WEAK_GROUNDING_SCENARIOS[2],
      tiers: Array(10).fill("cheap"),
      fails: [2, 3, 5, 7, 8, 9],
      falseCitations: [2, 5, 8, 9],
      routerName: "always-cheap",
      reasonForTier: () => "Pinned to cheap tier; auth-01 chunk triggers plausible hallucination.",
    },
  ]
);

const exp02QueryOnly = buildSetupRuns(
  "weak-grounding-traps",
  "02",
  "query-only",
  "Query-only router",
  [
    {
      sliceKey: "graphql-ws",
      sliceName: "Unindexed protocols",
      icon: "query-only",
      scenario: WEAK_GROUNDING_SCENARIOS[0],
      tiers: ["cheap", "cheap", "cheap", "mid", "cheap", "cheap", "cheap", "cheap", "cheap", "cheap"],
      fails: [1, 2, 3, 5, 6, 9],
      falseCitations: [1, 3, 6, 9],
      routerName: "query-only-rules",
      reasonForTier: (t, f) =>
        `Looks like a standard ${f.query_word_count}-word single-feature FAQ -> ${t} tier (never saw score_entropy=${f.score_entropy.toFixed(4)}).`,
    },
    {
      sliceKey: "grpc-k8s",
      sliceName: "Infra & sidecar traps",
      icon: "query-only",
      scenario: WEAK_GROUNDING_SCENARIOS[1],
      tiers: Array(10).fill("cheap"),
      fails: [1, 2, 4, 6, 7, 10],
      falseCitations: [2, 4, 7],
      routerName: "query-only-rules",
      reasonForTier: (_, f) =>
        `12-word factual question ("What is the...") -> cheap tier without checking flat retrieval gap_1_k=${f.score_gap_1_k.toFixed(3)}.`,
    },
    {
      sliceKey: "saml-tf",
      sliceName: "Auth & IaC traps",
      icon: "query-only",
      scenario: WEAK_GROUNDING_SCENARIOS[2],
      tiers: ["cheap", "cheap", "cheap", "cheap", "mid", "cheap", "cheap", "cheap", "cheap", "cheap"],
      fails: [2, 3, 7, 8, 9],
      falseCitations: [2, 8, 9],
      routerName: "query-only-rules",
      reasonForTier: (t) =>
        `11-word yes/no capability question -> ${t} tier (blind to off-corpus dispersion).`,
    },
  ]
);

const exp02RagAware = buildSetupRuns(
  "weak-grounding-traps",
  "02",
  "rag-entropy-gate",
  "RAG-aware router (entropy + gap gate)",
  [
    {
      sliceKey: "graphql-ws",
      sliceName: "Unindexed protocols",
      icon: "rag-aware",
      scenario: WEAK_GROUNDING_SCENARIOS[0],
      tiers: ["top", "top", "top", "top", "top", "mid", "top", "top", "top", "top"],
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `Flat softmax score_entropy (${f.score_entropy.toFixed(4)}) + 4 unrelated docs -> escalated to ${t} tier for safe abstention.`,
    },
    {
      sliceKey: "grpc-k8s",
      sliceName: "Infra & sidecar traps",
      icon: "rag-aware",
      scenario: WEAK_GROUNDING_SCENARIOS[1],
      tiers: ["top", "mid", "top", "top", "mid", "top", "top", "mid", "top", "top"],
      fails: [5],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `Tiny gap_1_2 (${f.score_gap_1_2.toFixed(4)}) & score_entropy=${f.score_entropy.toFixed(4)} -> ${t} tier.`,
    },
    {
      sliceKey: "saml-tf",
      sliceName: "Auth & IaC traps",
      icon: "rag-aware",
      scenario: WEAK_GROUNDING_SCENARIOS[2],
      tiers: ["top", "top", "top", "mid", "top", "top", "top", "top", "mid", "top"],
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `Dispersion=${f.doc_dispersion.toFixed(2)} with flat top-k cosine band (${f.min_topk_score.toFixed(2)}–${f.top1_score.toFixed(2)}) -> ${t} tier.`,
    },
  ]
);

// Experiment 03: Sharp Single-Chunk Factual Lookups (Cost Savings Test)
const exp03AlwaysTop = buildSetupRuns(
  "single-doc-lookups",
  "03",
  "always-top",
  "Always top (unrouted baseline)",
  [
    {
      sliceKey: "quotas",
      sliceName: "Quotas & burst limits",
      icon: "top",
      scenario: SINGLE_DOC_SCENARIOS[0],
      tiers: Array(10).fill("top"),
      fails: [],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' ($1.00 / $4.00 per 1M tokens).",
    },
    {
      sliceKey: "headers",
      sliceName: "Idempotency codes",
      icon: "top",
      scenario: SINGLE_DOC_SCENARIOS[1],
      tiers: Array(10).fill("top"),
      fails: [],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' ($1.00 / $4.00 per 1M tokens).",
    },
    {
      sliceKey: "retention",
      sliceName: "DLQ & key prefixes",
      icon: "top",
      scenario: SINGLE_DOC_SCENARIOS[2],
      tiers: Array(10).fill("top"),
      fails: [],
      falseCitations: [],
      routerName: "always-top",
      reasonForTier: () => "Pinned to flagship tier 'top' ($1.00 / $4.00 per 1M tokens).",
    },
  ]
);

const exp03RagAware = buildSetupRuns(
  "single-doc-lookups",
  "03",
  "rag-aware",
  "RAG-aware router",
  [
    {
      sliceKey: "quotas",
      sliceName: "Quotas & burst limits",
      icon: "rag-aware",
      scenario: SINGLE_DOC_SCENARIOS[0],
      tiers: Array(10).fill("cheap"),
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (_, f) =>
        `Focused retrieval (${f.unique_doc_count} docs, top1=${f.top1_score.toFixed(3)}, gap_1_2=${f.score_gap_1_2.toFixed(3)}) -> cheap tier.`,
    },
    {
      sliceKey: "headers",
      sliceName: "Idempotency codes",
      icon: "rag-aware",
      scenario: SINGLE_DOC_SCENARIOS[1],
      tiers: ["cheap", "cheap", "cheap", "mid", "cheap", "cheap", "cheap", "cheap", "mid", "cheap"],
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        t === "cheap"
          ? `Sharp rank-1 margin (top1=${f.top1_score.toFixed(3)}, gap_1_2=${f.score_gap_1_2.toFixed(3)}) -> cheap tier.`
          : `15-word query with secondary SDK chunk -> mid tier.`,
    },
    {
      sliceKey: "retention",
      sliceName: "DLQ & key prefixes",
      icon: "rag-aware",
      scenario: SINGLE_DOC_SCENARIOS[2],
      tiers: ["cheap", "cheap", "cheap", "cheap", "cheap", "cheap", "mid", "cheap", "cheap", "cheap"],
      fails: [],
      falseCitations: [],
      routerName: "rag-heuristic-preview",
      reasonForTier: (t, f) =>
        `Concentrated evidence (unique_docs=${f.unique_doc_count}, top1=${f.top1_score.toFixed(3)}) -> ${t} tier.`,
    },
  ]
);

export const EXPERIMENTS: BenchmarkExperiment[] = [
  {
    slug: "multi-doc-dispersion",
    number: "01",
    date: "25 December 2026",
    totalTries: 120,
    title: "Short questions that hide a four-document join",
    lead: "A query-only router sent 12-word outage questions to the 20B tier and missed cross-doc exclusions in 14 of 30 tries. Reading FAISS dispersion before routing cut failures to 2 of 30 while still saving 33% against Always-Top.",
    whatWeFound: [
      {
        heading: "Prompt length is a trap in RAG",
        body: "Questions like 'Do frozen webhook retries burn SLA credit eligibility during a strict-residency outage?' are only 12 words long and carry no explicit 'compare and contrast' phrasing. Query-only heuristics routed 25 of 30 tries to gpt-oss-20b, which quoted the first matching exclusion and inverted the answer 14 times.",
      },
      {
        heading: "Retrieval dispersion catches the join before any LLM runs",
        body: "In FAISS (BAAI/bge-small-en-v1.5), those same 12-word prompts pull top-5 chunks from 3 to 4 distinct source files (doc_dispersion >= 0.60, score_gap_1_2 < 0.021). Escalating on retrieval spread cut unfaithful replies from 14/30 down to 2/30.",
      },
      {
        heading: "False citations cluster on under-routed joins",
        body: "Nine of the 17 failures on Always-Cheap cited a real bracketed [doc_id] (marked with a center dot in the matrix) while stating the exact opposite of the multi-document rule.",
      },
    ],
    sampleQueryPrompt:
      "Do frozen webhook retries burn SLA credit eligibility during a strict-residency outage?",
    sampleQueryContextNote:
      "12 words on the surface — yet top-5 FAISS retrieval pulls [sla-05], [failover-08], [webhooks-04], and [residency-07] with score_gap_1_2 = 0.0207.",
    setups: [
      {
        key: exp01AlwaysCheap.slices[0].runs[0].setupKey,
        name: "Always cheap (no router)",
        description:
          "Every query goes to gpt-oss-20b ($0.08 / $0.30 per 1M). Cheapest possible bill, highest failure rate on cross-doc exceptions.",
        systemRuleSummary: "router = FixedTierRouter(ModelTier.CHEAP)",
        routerPromptOrCode: `router = FixedTierRouter(ModelTier.CHEAP)\n# Always invokes groq/openai/gpt-oss-20b regardless of query or FAISS scores.`,
        ...exp01AlwaysCheap,
      },
      {
        key: exp01QueryOnly.slices[0].runs[0].setupKey,
        name: "Query-only router",
        description:
          "Routes on word count and surface synthesis keywords before retrieval. Short multi-hop prompts slip straight through to 20B.",
        systemRuleSummary: "router = QueryOnlyRouter() # ignores RetrievalFeatures",
        routerPromptOrCode: `if word_count <= 14 and not COMPLEX_QUERY_KEYWORDS.search(query):\n    return RoutingDecision(tier=ModelTier.CHEAP, reason="Short surface query")\n# Blind to unique_doc_count=4 and score_gap_1_2=0.0023`,
        ...exp01QueryOnly,
      },
      {
        key: exp01RagAware.slices[0].runs[0].setupKey,
        name: "RAG-aware router",
        description:
          "Extracts 13 FAISS retrieval signals first. Escalates to 27B or 120B when chunks scatter across 3–4 docs with flat cosine margins.",
        systemRuleSummary:
          "doc_dispersion >= 0.80 and score_gap_1_2 < 0.05 -> TOP; unique_docs >= 3 -> MID",
        routerPromptOrCode: `if (f.unique_doc_count >= 4 and f.query_word_count >= 12) or (\n    f.doc_dispersion >= 0.8 and f.score_gap_1_2 < 0.05\n):\n    return RoutingDecision(tier=ModelTier.TOP, reason="Multi-doc synthesis signal")`,
        ...exp01RagAware,
      },
      {
        key: exp01AlwaysTop.slices[0].runs[0].setupKey,
        name: "Always top (flagship ceiling)",
        description:
          "Every query runs on gpt-oss-120b ($1.00 / $4.00 per 1M). Establishes the accuracy ceiling and 100% baseline spend.",
        systemRuleSummary: "router = FixedTierRouter(ModelTier.TOP)",
        routerPromptOrCode: `router = FixedTierRouter(ModelTier.TOP)\n# Always invokes groq/openai/gpt-oss-120b ($1.00 in / $4.00 out per 1M tokens).`,
        ...exp01AlwaysTop,
      },
    ],
    limits: [
      "Evaluated across three Groq-hosted open-weight tiers via LiteLLM: gpt-oss-20b (Cheap), Qwen 3.8 27B (Mid), and gpt-oss-120b (Top).",
      "Retrieval uses local ONNX BAAI/bge-small-en-v1.5 embeddings over 700-character chunks (120-character overlap, top_k = 5).",
      "Ten queries per slice per setup (120 runs in Experiment 01). Reference USD prices follow the monotonic tier table in .env.example.",
      "A try counts as failed if it omits a governing exception chunk or states an inverted policy outcome.",
    ],
  },
  {
    slug: "weak-grounding-traps",
    number: "02",
    date: "25 December 2026",
    totalTries: 90,
    title: "Out-of-corpus traps where dense retrieval comes back flat",
    lead: "Dense embeddings never return an empty list: off-corpus questions about GraphQL or gRPC still score 0.69–0.73 in BGE-small, and the 20B model fabricated answers in 19 of 30 tries. Gating on softmax score entropy cut hallucinations to 1 of 30.",
    whatWeFound: [
      {
        heading: "Raw top-1 cosine similarity stays deceptively high off-corpus",
        body: "With BAAI/bge-small-en-v1.5, asking about unindexed GraphQL WebSockets or Kubernetes gRPC sidecars still produces top1_score between 0.699 and 0.736 because domain terms ('Starter workspace', 'eu-west-1') match real chunks.",
      },
      {
        heading: "Softmax score entropy exposes the flat top-k band",
        body: "What collapses on out-of-corpus traps is not raw similarity—it is margin sharpness. All five retrieved chunks bunch within 0.026 of each other across 4 unrelated documents, pushing temperature-scaled score_entropy above 0.996.",
      },
      {
        heading: "Cheap models splice neighboring numbers into plausible fiction",
        body: "Given tangential chunks mentioning a 15-second Python HTTP timeout and a 10-second webhook consumer limit, gpt-oss-20b confidently invented a '15-second WebSocket heartbeat' and cited real [doc_id] tags in 13 of 19 failures.",
      },
    ],
    sampleQueryPrompt:
      "How do I configure GraphQL subscriptions and WebSocket heartbeats on a Starter workspace?",
    sampleQueryContextNote:
      "Neither GraphQL nor WebSockets exist in corpus.jsonl — yet FAISS returns 5 chunks (top1 = 0.6996, min_k = 0.6738, score_entropy = 0.9971).",
    setups: [
      {
        key: exp02AlwaysCheap.slices[0].runs[0].setupKey,
        name: "Always cheap (no retrieval gate)",
        description:
          "Top-5 FAISS chunks are stuffed directly into gpt-oss-20b. Neighboring timeout numbers trigger confident hallucinations.",
        systemRuleSummary: "router = FixedTierRouter(ModelTier.CHEAP)",
        routerPromptOrCode: `# No retrieval entropy check; top-5 chunks always passed to 20B tier.`,
        ...exp02AlwaysCheap,
      },
      {
        key: exp02QueryOnly.slices[0].runs[0].setupKey,
        name: "Query-only router",
        description:
          "Sees a clean 11-to-13 word developer 'How do I...' question and routes 28 of 30 tries to Cheap.",
        systemRuleSummary: "router = QueryOnlyRouter() # blind to score_entropy=0.997",
        routerPromptOrCode: `# Surface form matches standard single-feature FAQ -> ModelTier.CHEAP`,
        ...exp02QueryOnly,
      },
      {
        key: exp02RagAware.slices[0].runs[0].setupKey,
        name: "RAG-aware router (entropy + gap gate)",
        description:
          "Detects flat score_entropy (>= 0.995) paired with high doc_dispersion and escalates to 120B, which abstains cleanly.",
        systemRuleSummary:
          "top1_score < 0.35 or (score_entropy > 0.99 and doc_dispersion >= 0.6) -> TOP",
        routerPromptOrCode: `if f.top1_score < 0.35 or (f.doc_dispersion >= 0.8 and f.score_gap_1_2 < 0.05):\n    return RoutingDecision(tier=ModelTier.TOP, reason="Weak/flat grounding -> escalate")`,
        ...exp02RagAware,
      },
    ],
    stackedSection: {
      title: "How models failed when top-5 retrieval came back flat",
      subtitle:
        "Across 30 off-corpus trap tries per setup, split between outright fabricated settings, hedged partial guesses, and clean abstentions.",
      legendImmediate: "Fabricated setting + cited real doc",
      legendHedged: "Guessed from neighboring numbers",
      legendClean: "Abstained cleanly (cited missing docs)",
      rows: [
        {
          setupName: "Always cheap",
          setupNote: "gpt-oss-20b on all 30 traps",
          total: 30,
          immediateFail: 13,
          hedgedFail: 6,
          cleanPass: 11,
          summaryLine: "13 fabricated citations, 6 ungrounded guesses, 11 clean abstentions.",
        },
        {
          setupName: "Query-only router",
          setupNote: "28 cheap · 2 mid · 0 top",
          total: 30,
          immediateFail: 11,
          hedgedFail: 6,
          cleanPass: 13,
          summaryLine: "11 fabricated citations, 6 ungrounded guesses, 13 clean abstentions.",
        },
        {
          setupName: "RAG-aware router",
          setupNote: "0 cheap · 5 mid · 25 top",
          total: 30,
          immediateFail: 0,
          hedgedFail: 1,
          cleanPass: 29,
          summaryLine: "0 fabricated citations, 1 hedged guess on mid, 29 clean abstentions.",
        },
      ],
    },
    limits: [
      "Traps were authored to share vocabulary ('Starter', 'eu-west-1', 'Bearer tokens') with indexed NexusCloud docs while asking about absent protocols.",
      "Grading checks whether the reply explicitly states the requested feature is absent from the retrieved context.",
      "An alternative production defense is pre-LLM abstention without calling TOP; here we test model routing alone.",
    ],
  },
  {
    slug: "single-doc-lookups",
    number: "03",
    date: "25 December 2026",
    totalTries: 60,
    title: "Sharp single-chunk lookups where flagship tokens are pure waste",
    lead: "When rank-1 similarity clears 0.83 with a >0.068 margin over rank-2 inside 1–2 source docs, keeping queries on the 20B tier matched flagship accuracy (0 failures in 30 tries) while cutting reference token spend by 89.4%.",
    whatWeFound: [
      {
        heading: "Large score_gap_1_2 predicts safe 20B execution",
        body: "Direct factual questions ('What is the Pro plan rate limit and burst cap?', 'How long are failed webhooks retained in the DLQ?') land in 1–2 chunks of a single document with score_gap_1_2 between 0.068 and 0.081.",
      },
      {
        heading: "89.4% cost reduction with zero accuracy drop",
        body: "Routing 27 of 30 tries to gpt-oss-20b ($0.08/$0.30 per 1M) and 3 borderline tries to Qwen 3.8 27B reduced total 30-query reference spend from $0.0384 (Always-Top) down to $0.0041, with 0/30 unfaithful answers.",
      },
    ],
    sampleQueryPrompt: "What is the Pro plan rate limit and burst cap?",
    sampleQueryContextNote:
      "Rank-1 chunk [limits-02#c0] scores 0.8481 with gap_1_2 = 0.0764 and doc_dispersion = 0.40.",
    setups: [
      {
        key: exp03AlwaysTop.slices[0].runs[0].setupKey,
        name: "Always top (unrouted baseline)",
        description:
          "Sends routine single-chunk lookups to gpt-oss-120b. Zero failures, 12.5x higher input token cost than needed.",
        systemRuleSummary: "router = FixedTierRouter(ModelTier.TOP)",
        routerPromptOrCode: `router = FixedTierRouter(ModelTier.TOP) # 0% cost savings`,
        ...exp03AlwaysTop,
      },
      {
        key: exp03RagAware.slices[0].runs[0].setupKey,
        name: "RAG-aware router",
        description:
          "Keeps concentrated lookups (unique_docs <= 2, top1 >= 0.55 or gap_1_2 >= 0.06) on gpt-oss-20b, cutting spend by 89.4%.",
        systemRuleSummary:
          "unique_doc_count <= 2 and (top1_score >= 0.55 or score_gap_1_2 >= 0.06) -> CHEAP",
        routerPromptOrCode: `if f.unique_doc_count <= 2 and (f.top1_score >= 0.55 or f.score_gap_1_2 >= 0.06):\n    return RoutingDecision(tier=ModelTier.CHEAP, reason="Focused single-doc retrieval")`,
        ...exp03RagAware,
      },
    ],
    limits: [
      "Covers single-fact and two-fact lookups directly stated within a single 700-character chunk.",
      "Reference savings compare actual tier token prices against running identical prompt/completion token counts on Always-Top.",
    ],
  },
];

export function getAllRuns(): BenchmarkRun[] {
  const all: BenchmarkRun[] = [];
  for (const exp of EXPERIMENTS) {
    for (const setup of exp.setups) {
      for (const slice of setup.slices) {
        all.push(...slice.runs);
      }
    }
  }
  return all;
}

export function getExperimentBySlug(slug: string): BenchmarkExperiment | undefined {
  return EXPERIMENTS.find((e) => e.slug === slug);
}

export function getRunById(id: string): BenchmarkRun | undefined {
  return getAllRuns().find((r) => r.id === id);
}

export const TOTAL_PUBLIC_TRIES = EXPERIMENTS.reduce(
  (acc, exp) => acc + exp.totalTries,
  0
);
