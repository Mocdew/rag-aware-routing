export type ModelTierKey = "cheap" | "mid" | "top";

export interface TierSpec {
  tier: ModelTierKey;
  label: string;
  slug: string;
  inputPer1M: number;
  outputPer1M: number;
  workload: string;
}

/** Mirrors the default tier ladder in `src/rag_router/config.py`. */
export const TIER_CATALOG: Record<ModelTierKey, TierSpec> = {
  cheap: {
    tier: "cheap",
    label: "gpt-oss-20b",
    slug: "groq/openai/gpt-oss-20b",
    inputPer1M: 0.08,
    outputPer1M: 0.3,
    workload: "Greetings, FAQs, single-chunk lookups",
  },
  mid: {
    tier: "mid",
    label: "Qwen 3.8 27B",
    slug: "groq/qwen/qwen3.8-27b",
    inputPer1M: 0.3,
    outputPer1M: 1.0,
    workload: "Synthesis across two or three chunks",
  },
  top: {
    tier: "top",
    label: "gpt-oss-120b",
    slug: "groq/openai/gpt-oss-120b",
    inputPer1M: 1.0,
    outputPer1M: 4.0,
    workload: "Multi-document joins, weak retrieval",
  },
};
