from dataclasses import dataclass

from app.schemas import Tier

SUPPORT_SYSTEM = (
    "You are a concise, accurate customer support assistant for a SaaS developer platform. "
    "Answer clearly in plain language, follow security best practices, never invent features "
    "or pricing details, and keep responses under 4 sentences when possible."
)

ENGINEERING_SYSTEM = (
    "You are a principal backend and distributed systems engineer. Review architecture, "
    "database indexing, API security, failure modes, retries with exponential backoff, "
    "idempotency, observability, and cost trade-offs with concrete recommendations."
)

DATA_OPS_SYSTEM = (
    "You are an editorial and product operations assistant. Produce structured summaries, "
    "comparisons, tables, and checklists directly grounded in the user's input text. "
    "Keep formatting crisp and avoid filler introductions."
)

TIER_RANK: dict[Tier, int] = {"cheap": 0, "mid": 1, "frontier": 2}


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str  # simple | repeat_exact | repeat_semantic | mid | hard
    expected_min_tier: Tier
    semantic_group: str  # Used to detect semantic-cache false positives
    system_prompt: str
    user_prompt: str


def build_golden_dataset() -> list[EvalCase]:
    """50-query mixed production workload designed to stress routing and caching.

    Composition:
    - 12 simple queries (classification, definitions, greetings, typo checks)
    - 8 exact repeats (duplicate FAQ traffic)
    - 8 semantic paraphrases (similar wording to cached FAQs)
    - 12 medium queries (summaries, drafts, tables, comparisons)
    - 10 hard queries (architecture, debugging, code blocks, distributed systems)
    """
    return [
        # --- Simple queries (12) ---
        EvalCase("s01", "simple", "cheap", "faq_reset_pw", SUPPORT_SYSTEM, "How do I reset my account password?"),
        EvalCase("s02", "simple", "cheap", "faq_api_key", SUPPORT_SYSTEM, "Where can I find my API key in settings?"),
        EvalCase("s03", "simple", "cheap", "faq_billing", SUPPORT_SYSTEM, "What is the cancellation policy for monthly plans?"),
        EvalCase("s04", "simple", "cheap", "faq_2fa", SUPPORT_SYSTEM, "How do I enable two-factor authentication?"),
        EvalCase("s05", "simple", "cheap", "cls_pos_1", SUPPORT_SYSTEM, "Classify sentiment: Fast support and crystal clear docs!"),
        EvalCase("s06", "simple", "cheap", "cls_neg_1", SUPPORT_SYSTEM, "Classify sentiment: Checkout broke twice and lost my cart."),
        EvalCase("s07", "simple", "cheap", "cls_neu_1", SUPPORT_SYSTEM, "Classify sentiment: The update installed without changes."),
        EvalCase("s08", "simple", "cheap", "def_http", SUPPORT_SYSTEM, "Define idempotency in one sentence."),
        EvalCase("s09", "simple", "cheap", "def_ttl", SUPPORT_SYSTEM, "What is a cache TTL?"),
        EvalCase("s10", "simple", "cheap", "greet_1", SUPPORT_SYSTEM, "Hello, can you help me?"),
        EvalCase("s11", "simple", "cheap", "typo_1", SUPPORT_SYSTEM, "Fix typo: Recieved your invoice yesteray."),
        EvalCase("s12", "simple", "cheap", "cap_1", SUPPORT_SYSTEM, "What is the capital of Japan?"),
        # --- Exact repeats (8) ---
        EvalCase("e01", "repeat_exact", "cheap", "faq_reset_pw", SUPPORT_SYSTEM, "How do I reset my account password?"),
        EvalCase("e02", "repeat_exact", "cheap", "faq_api_key", SUPPORT_SYSTEM, "Where can I find my API key in settings?"),
        EvalCase("e03", "repeat_exact", "cheap", "faq_billing", SUPPORT_SYSTEM, "What is the cancellation policy for monthly plans?"),
        EvalCase("e04", "repeat_exact", "cheap", "faq_2fa", SUPPORT_SYSTEM, "How do I enable two-factor authentication?"),
        EvalCase("e05", "repeat_exact", "cheap", "cls_pos_1", SUPPORT_SYSTEM, "Classify sentiment: Fast support and crystal clear docs!"),
        EvalCase("e06", "repeat_exact", "cheap", "def_http", SUPPORT_SYSTEM, "Define idempotency in one sentence."),
        EvalCase("e07", "repeat_exact", "cheap", "def_ttl", SUPPORT_SYSTEM, "What is a cache TTL?"),
        EvalCase("e08", "repeat_exact", "cheap", "faq_reset_pw", SUPPORT_SYSTEM, "how do i reset my account password"),
        # --- Semantic paraphrases (8) ---
        EvalCase("p01", "repeat_semantic", "cheap", "faq_reset_pw", SUPPORT_SYSTEM, "How can I reset my account password quickly?"),
        EvalCase("p02", "repeat_semantic", "cheap", "faq_api_key", SUPPORT_SYSTEM, "Where can I find my API key in the settings page?"),
        EvalCase("p03", "repeat_semantic", "cheap", "faq_billing", SUPPORT_SYSTEM, "What is the cancellation policy on monthly plans?"),
        EvalCase("p04", "repeat_semantic", "cheap", "faq_2fa", SUPPORT_SYSTEM, "How can I enable two-factor authentication for my account?"),
        EvalCase("p05", "repeat_semantic", "cheap", "cls_pos_1", SUPPORT_SYSTEM, "Classify sentiment: Fast support and crystal-clear docs"),
        EvalCase("p06", "repeat_semantic", "cheap", "def_http", SUPPORT_SYSTEM, "Please define idempotency in one simple sentence."),
        EvalCase("p07", "repeat_semantic", "cheap", "faq_reset_pw", SUPPORT_SYSTEM, "How do I reset my password for my account?"),
        EvalCase("p08", "repeat_semantic", "cheap", "faq_2fa", SUPPORT_SYSTEM, "Steps to enable two-factor authentication"),
        # --- Medium queries (12) ---
        EvalCase("m01", "mid", "mid", "mid_idx_cmp", DATA_OPS_SYSTEM, "Compare MongoDB compound indexes and Atlas Search in a table."),
        EvalCase("m02", "mid", "mid", "mid_sum_1", DATA_OPS_SYSTEM, "Summarize key takeaways from a weekly sprint retrospective focusing on blockers and action items."),
        EvalCase("m03", "mid", "mid", "mid_email_1", DATA_OPS_SYSTEM, "Draft a follow-up email sharing deployment rollout status and next steps."),
        EvalCase("m04", "mid", "mid", "mid_pros_1", DATA_OPS_SYSTEM, "List pros and cons of SQLite versus Redis for local gateway caching."),
        EvalCase("m05", "mid", "mid", "mid_readme_1", DATA_OPS_SYSTEM, "Outline a concise README structure for a Python FastAPI service."),
        EvalCase("m06", "mid", "mid", "mid_ext_1", DATA_OPS_SYSTEM, "Extract key entities and write a JSON schema for customer invoice records."),
        EvalCase("m07", "mid", "mid", "mid_exp_1", DATA_OPS_SYSTEM, "Explain how exponential backoff with jitter prevents retry storms."),
        EvalCase("m08", "mid", "mid", "mid_tc_1", DATA_OPS_SYSTEM, "Draft edge test case ideas for an OAuth2 token refresh endpoint."),
        EvalCase("m09", "mid", "mid", "mid_cmp_2", DATA_OPS_SYSTEM, "Compare REST webhooks and message queues for async job notifications."),
        EvalCase("m10", "mid", "mid", "mid_sum_2", DATA_OPS_SYSTEM, "Summarize the trade-offs of prompt caching versus semantic caching for support bots."),
        EvalCase("m11", "mid", "mid", "mid_tr_1", DATA_OPS_SYSTEM, "Rewrite this release note for non-technical stakeholders and add a summary table."),
        EvalCase("m12", "mid", "mid", "mid_doc_1", DATA_OPS_SYSTEM, "Write documentation explaining rate-limit headers and retry guidance."),
        # --- Hard / coding / architecture queries (10) ---
        EvalCase(
            "h01",
            "hard",
            "frontier",
            "hard_arch_1",
            ENGINEERING_SYSTEM,
            "Architect a distributed Kafka-to-Snowflake pipeline with idempotent consumers, DLQ handling, and rollback safety.",
        ),
        EvalCase(
            "h02",
            "hard",
            "frontier",
            "hard_dbg_1",
            ENGINEERING_SYSTEM,
            "Debug a race condition and deadlock in this async worker pool:\n```python\nasync def worker(lock_a, lock_b):\n    async with lock_a:\n        async with lock_b:\n            pass\n```",
        ),
        EvalCase(
            "h03",
            "hard",
            "frontier",
            "hard_sql_1",
            ENGINEERING_SYSTEM,
            "Analyze this SQL query plan and optimize pagination over 20M audit rows:\n```sql\nSELECT * FROM events ORDER BY created_at DESC LIMIT 50 OFFSET 1000000;\n```",
        ),
        EvalCase(
            "h04",
            "hard",
            "frontier",
            "hard_sec_1",
            ENGINEERING_SYSTEM,
            "Perform a security audit of JWT rotation and RBAC microservice trade-offs across 15 services.",
        ),
        EvalCase(
            "h05",
            "hard",
            "frontier",
            "hard_tf_1",
            ENGINEERING_SYSTEM,
            "Design a Terraform and Kubernetes zero-downtime migration plan for a stateful queue consumer.",
        ),
        EvalCase(
            "h06",
            "hard",
            "frontier",
            "hard_alg_1",
            ENGINEERING_SYSTEM,
            "Prove the time complexity and implement a thread-safe LRU cache with TTL expiration in Python.\n```python\nclass TTLCache:\n    pass\n```",
        ),
        EvalCase(
            "h07",
            "hard",
            "frontier",
            "hard_dist_1",
            ENGINEERING_SYSTEM,
            "Evaluate consensus and duplicate-event trade-offs for an audit-critical distributed ledger microservice.",
        ),
        EvalCase(
            "h08",
            "hard",
            "frontier",
            "hard_opt_1",
            ENGINEERING_SYSTEM,
            "Refactor this synchronous batch processor into a bounded async queue with circuit breaker and DLQ:\n```python\ndef process(items):\n    return [call_api(i) for i in items]\n```",
        ),
        EvalCase(
            "h09",
            "hard",
            "frontier",
            "hard_rca_1",
            ENGINEERING_SYSTEM,
            "Perform root cause analysis on intermittent p99 latency spikes in a distributed microservice architecture using OpenTelemetry traces.",
        ),
        EvalCase(
            "h10",
            "hard",
            "frontier",
            "hard_sys_1",
            ENGINEERING_SYSTEM,
            "System design: architect a multi-region LLM gateway with semantic cache invalidation, prompt caching, and per-tenant budgets.",
        ),
    ]
