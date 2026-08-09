# Phase 2 — Prime Agent Integration (`agent/`)

Phase 2 adds an **agentic self-improvement layer** on top of the working Phase-1
grounded spatial system. It integrates [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent)
(MIT) — a self-improving RLM harness built around a persistent IPython kernel
where tools, skills, and sub-agents are Python code — behind a thin adapter.

## Prime Agent is NOT an accuracy fix (Requirement 14.4)

**Activating Prime Agent does not, by itself, change the grounded model's
held-out accuracy.** Prime Agent adds *agentic self-improvement* (answering /
critiquing questions and proposing improvements), not the spatial signal that
makes the task learnable. The accuracy fix is **grounding**, delivered in
Phase 1 (feeding the model scene geometry). Grounding is the prerequisite:
running an agent on an ungrounded (~50%) model just spends frontier-LLM tokens
to critique noise.

Because of this, Phase 2 is **gated**. It may begin only after the Phase-1
grounded model is *directly measured* (not read from a cached flag) to beat
random on a labelled held-out subset of at least 200 samples — measured
held-out accuracy strictly greater than 0.60 — and it is **blocked entirely**
under a Branch C (ungroundable) grounding decision. See `agent/gate.py`.

> Phase-1 gate status at time of writing: **PASSED** (held-out 99.32% on n=292,
> well above the 0.60 threshold), so Phase 2 is authorized. The code still
> enforces the gate programmatically on every entrypoint.

## What this package contains (the integration boundary only)

This package builds the **integration boundary**, not a running agent. There are
no frontier-LLM keys and no sandbox runtime wired in, and **`prime-agent` is not
installed or imported**. Every external dependency is an injected interface:

| Interface (`agent/prime_adapter.py`) | Role | Real impl (operator-supplied) |
|---|---|---|
| `LLMClient` (Protocol) | Frontier-LLM reasoning engine | Anthropic / OpenAI / etc. client |
| `SandboxRuntime` (Protocol, `run_python(code) -> result`) | Executes kernel Python safely | Prime Agent sandbox / compute runtime |
| `PrimeAgentHarness` (Protocol) | The external Continual Harness | `prime-agent` package |
| `model_tool` (callable) | Phase-1 grounded model / `/api/predict` | already built in Phase 1 |
| `metrics_provider` | Kadane's streak scores + training-run history | Phase-1 self-learning loop / Supabase |

`FakeLLMClient`, `FakeSandbox`, and `FakePrimeAgentHarness` are provided for
fully offline tests.

### Modes (exactly one active at a time — R15.2)

- **Answerer / critic** (`adapter.answer(...)`): answers or critiques a spatial
  question using the Phase-1 model as a callable tool (R15.3).
- **Self-improvement** (`adapter.improve(...)`): inspects Kadane's worst-streak
  signal and training-run history and proposes improvements (R15.4).

### Safety properties enforced by the adapter

- **Sandbox-only execution** — every agent-generated action runs through
  `SandboxRuntime.run_python`; out-of-sandbox execution is rejected (R15.5,
  R16.5, R16.6).
- **Allow-listed effects** — sandboxed code can reach external state ONLY via
  the allow-listed effect callables injected into the kernel namespace (R15.6).
- **Skills as kernel code** — the three skills are registered as Python code in
  the persistent kernel (R15.7).
- **Fail-closed** — on LLM/sandbox timeout (default 30s, configurable) or budget
  exhaustion, the adapter halts all agent activity and records an
  operator-visible `FailClosedEvent`; **Phase-1 keeps operating** without the
  agentic layer (R16.2, R16.3).
- **Budget** — `AgentBudget` caps cumulative tokens + compute spend per window;
  activity that would exceed the cap is rejected *before* execution and the
  window totals are retained (R16.1, R16.4).
- **Scoped credentials** — the sandbox is provisioned with **no production DB
  write credentials**, only a scoped, operation-restricted API key. The adapter
  validates this at construction and rejects any config granting DB write
  access (R16.7).

## Wiring real Prime Agent + keys + sandbox later

The boundary is designed so the operator supplies the real pieces without
touching Phase-1 code:

1. **Install the harness** (out of scope here):
   `pip install prime-agent` and provision a sandbox/compute runtime.

2. **Implement the injected interfaces** against the real services. Each just
   needs to satisfy the Protocol:

   ```python
   class RealLLM:  # satisfies agent.prime_adapter.LLMClient
       def complete(self, prompt, *, max_tokens=512):
           # call your frontier-LLM provider with the API key from env
           ...
           return LLMResponse(text=..., tokens=...)

   class RealSandbox:  # satisfies SandboxRuntime
       def run_python(self, code):  # execute in the Prime Agent kernel
           ...
           return SandboxResult(ok=True, value=...)
   ```

3. **Provide credentials via env** (see `.env.example`): frontier-LLM API key(s)
   for the reasoning engine, and a **scoped** API key for the sandbox. Do **not**
   give the sandbox `SUPABASE_SERVICE_ROLE_KEY`, a database URL, or any DB write
   credential — `validate_sandbox_credentials` will reject such a config.

4. **Verify the gate, then construct the adapter:**

   ```python
   from agent.gate import verify_phase2_gate
   from agent.budget import AgentBudget
   from agent.prime_adapter import PrimeAgentAdapter, AgentMode

   gate = verify_phase2_gate(branch="A_geometry")  # measures held-out accuracy directly
   adapter = PrimeAgentAdapter(
       harness=RealPrimeAgentHarness(...),
       llm=RealLLM(),
       sandbox=RealSandbox(...),
       budget=AgentBudget(max_tokens=200_000, max_compute_spend=50.0, window="daily"),
       sandbox_config={"scoped_api_key": os.environ["SANDBOX_API_KEY"],
                       "allowed_operations": ["predict", "read_metrics"]},
       gate=gate,
       model_tool=call_api_predict,          # /api/predict caller
       metrics_provider=self_learning_metrics,
       timeout_seconds=30,
   )
   adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
   result = adapter.answer("...is the chair left or right of the table?", scene_ref)
   ```

   If the gate has not passed (or the decision is Branch C), the constructor
   raises `PhaseGateError` and the agent never starts.
