# mynah-s2s V2 — common tasks. `make` or `make help` lists them.
# Everything lives under MYNAH_HOME (default ~/mynah-s2s; keep this repository clone elsewhere).
# Extra flags for the underlying scripts: make demo ARGS="--preset reference", make multi ARGS="--fc-merge off".
SHELL := /bin/bash
M := bash v2/scripts/mynah.sh
ITEM ?= t02
WS_ITEM ?= q03
GROUP ?=

.DEFAULT_GOAL := help
.PHONY: hybrid-multi-setup hybrid-multi-plan hybrid-multi-serve hybrid-multi hybrid-african-setup hybrid-african-plan hybrid-african-serve hybrid-african test-engine \
	smoke soak test-engine-torch test-hybrid-multi-gpu test-hybrid-multi-e2e test-hybrid-african-e2e hybrid-multi-lang-suite traces help setup setup-all setup-tts setup-asr doctor ws-check corpus test-cpu test-gpu demo e2e-fc e2e-corpus multi multi-notools \
        multi-mixed custom serve int4-pack w8-pack client webui webui-gpu asr score reproduce \
        f2 f2-setup f2-plan f2-serve f2-webui f2-traces f2-lang-suite test-f2 test-f2-torch test-f2-gpu test-f2-e2e e2e-samples \
        f3 f3-setup f3-plan f3-serve test-f3-e2e voicechat

help: ## show this list
	@echo "mynah-s2s (work in progress)"
	@echo "  hybrid-multi profile (15 languages, recommended): make hybrid-multi-setup -> make hybrid-multi"
	@echo "  hybrid-african profile (10 African languages):   make hybrid-african-setup -> make hybrid-african"
	@echo "  hybrid-multi talker: phoneme Pocket TTS is the default; use TALKER=delta to compare"
	@echo "  voicechat profile (English, one 11B model):  make setup -> make doctor -> make voicechat"
	@echo "  test suites:       make setup-all -> make doctor -> make corpus -> make demo -> e2e-fc / multi / custom"
	@grep -E '^[a-z][a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-26s %s\n", $$1, $$2}'

setup: ## core runtime: engine venv, NeMo Speech, CUDA kernels for your GPU, VoiceChat weights (~42 GB)
	bash v2/scripts/setup_cuda.sh
setup-all: ## core runtime + synthetic test-audio TTS + evaluation ASR (everything the test suites use)
	bash v2/scripts/setup_cuda.sh --all
setup-tts: ## add / repair only the test-audio TTS (Qwen3-TTS 0.6B)
	bash v2/scripts/setup_cuda.sh --only tts
setup-asr: ## add / repair only the evaluation ASR (Omnilingual ASR CTC 3B v2, own venv)
	bash v2/scripts/setup_cuda.sh --only asr
doctor: ## check the core runtime (required) and the test TTS / ASR / audio (optional); prints the fix
	@$(M) doctor

corpus: ## render the synthetic test audio (40 corpus items, 9 capability items, 7 multi-call conversations)
	$(M) corpus
test-cpu: ## unit tests, no GPU or weights needed
	$(M) test-cpu
test-gpu: ## GPU tests (weights needed)
	$(M) test-gpu

# ---- the hybrid engine (hybrid/): profiles hybrid-multi and hybrid-african -----------------------------------------
# HYBRID_PYTHON: a Python with hybrid/requirements.txt (torch with CUDA for serving; pytest + numpy for test-engine).
# HYBRID_LLM (hybrid-multi): qwen4b (recommended, Qwen3.5-4B int8) | moe (Qwen3.6-35B-A3B NVFP4, Blackwell) | moe-awq
# (the same MoE in AWQ int4) | nano (Nemotron Nano 9B v2, legacy). HYBRID_LANGS: the hybrid-multi languages to set up.
# MULTI_ENV / AFRICAN_ENV: the paths a setup writes (by hand: hybrid/scripts/african.env.example).
# hybrid-multi defaults to TALKER=phonemes: one phoneme model for every EU language; TALKER=delta compares the
# legacy English-base + per-language delta loader. The African profile keeps AfricaTTS as its default.
# The old names (F2_PYTHON, F2_LLM, F2_LANGS, F2_HF_HOME, F2_ENV, F3_ENV, F2_ARGS, F3_ARGS, F3_OMNI, F2_TALKER_MODE,
# F3_TALKER_MODE, F2_TRACE_DIR, and F2_* / F3_* in env files) still work.
HYBRID_LANGS_DEFAULT := it,en,fr
HYBRID_PYTHON ?= $(or $(F2_PYTHON),python3)
HYBRID_LLM ?= $(or $(F2_LLM),qwen4b)
HYBRID_LANGS ?= $(or $(F2_LANGS),$(HYBRID_LANGS_DEFAULT))
HYBRID_HF_HOME ?= $(or $(F2_HF_HOME),$(HOME)/mynah-s2s/hf)
HYBRID_TRACE_DIR ?= $(or $(F2_TRACE_DIR),$(CURDIR)/.hybrid-traces)
# recorded e2e caller lines (HF dataset gabrione/mynah-s2s-e2e-samples): make e2e-samples, or E2E_SAMPLES=1 on a setup
E2E_DIR ?= $(HOME)/mynah-s2s/e2e-samples
E2E_SAMPLES ?= 0
# an env file: the new name, else the old one if only that exists
env_file = $(if $(wildcard $(HYBRID_HF_HOME)/$(1)),$(HYBRID_HF_HOME)/$(1),$(if $(wildcard $(HYBRID_HF_HOME)/$(2)),$(HYBRID_HF_HOME)/$(2),$(HYBRID_HF_HOME)/$(1)))
MULTI_ENV ?= $(or $(F2_ENV),$(call env_file,hybrid-multi.env,f2.env))
AFRICAN_ENV ?= $(or $(F3_ENV),$(call env_file,hybrid-african.env,f3.env))
MULTI_ARGS ?= $(F2_ARGS)
AFRICAN_ARGS ?= $(F3_ARGS)
AFRICAN_OMNI ?= $(or $(F3_OMNI),1b)
TALKER ?=
MULTI_TALKER_MODE ?= $(or $(F2_TALKER_MODE),$(if $(filter delta,$(TALKER)),delta,phonemes-eu))
AFRICAN_TALKER_MODE ?= $(or $(F3_TALKER_MODE),$(if $(filter phonemes,$(TALKER)),phonemes-africa,$(filter-out delta,$(TALKER))))
# a value from the sourced env file, under its new or old name
envv = $${HYBRID_$(1):-$${F2_$(1):-$$F3_$(1)}}
MULTI_SERVE_ARGS = --pocket-preload "$(call envv,LANGS)" $(if $(MULTI_TALKER_MODE),--talker-mode $(MULTI_TALKER_MODE)) \
	$(MULTI_ARGS)
AFRICAN_SERVE_ARGS = --profile hybrid-african --qwen-src $(CURDIR) --qwen-python $(HYBRID_PYTHON) \
	--ears-python "$(call envv,EARS_PYTHON)" --africa-python "$(call envv,AFRICA_PYTHON)" --africa-device cuda --omni-device cuda \
	--voice caller="$(call envv,CALLER_VOICE)" $(if $(AFRICAN_TALKER_MODE),--talker-mode $(AFRICAN_TALKER_MODE)) $(AFRICAN_ARGS)
TRACE_DB = --trace-db $(HYBRID_TRACE_DIR)/f2_traces.sqlite
hybrid-multi-setup: ## hybrid-multi profile: download ears, Qwen3.5 4B and the default 14-language phoneme talker (TALKER=delta keeps the legacy packages)
	$(HYBRID_PYTHON) hybrid/scripts/setup_multi.py --llm $(HYBRID_LLM) --langs $(HYBRID_LANGS) --hf-home $(HYBRID_HF_HOME) \
		--env-file $(MULTI_ENV) $(if $(filter phonemes-eu,$(MULTI_TALKER_MODE)),--phonemes)
	@if [ "$(E2E_SAMPLES)" = 1 ]; then $(HYBRID_PYTHON) hybrid/scripts/fetch_e2e_samples.py --part multi --out "$(E2E_DIR)"; fi
hybrid-multi-plan: ## hybrid-multi profile: what hybrid-multi-setup would download, with sizes (nothing downloaded)
	$(HYBRID_PYTHON) hybrid/scripts/setup_multi.py --llm $(HYBRID_LLM) --langs $(HYBRID_LANGS) --hf-home $(HYBRID_HF_HOME) --dry-run \
		$(if $(filter phonemes-eu,$(MULTI_TALKER_MODE)),--phonemes)
hybrid-multi-serve: ## hybrid-multi profile: WebSocket server on :8772 (paths from MULTI_ENV, extra server flags in MULTI_ARGS)
	set -a; . "$(MULTI_ENV)"; set +a; PYTHONPATH="$(CURDIR)/v2/src$${PYTHONPATH:+:$$PYTHONPATH}" HF_HUB_OFFLINE=1 $(HYBRID_PYTHON) \
		hybrid/server/serve.py --port 8772 --trace-dir "$(HYBRID_TRACE_DIR)" $(MULTI_SERVE_ARGS)
hybrid-multi: ## hybrid-multi profile (15 languages, recommended): server + web UI on http://127.0.0.1:8787
	set -a; . "$(MULTI_ENV)"; set +a; $(MAKE) webui-gpu ENGINE=hybrid WEBUI_PYTHON="$(HYBRID_PYTHON)" \
		HYBRID_SERVE_ARGS="$(MULTI_SERVE_ARGS)" WEBUI_ARGS="$(TRACE_DB) $(WEBUI_ARGS)"
hybrid-african-setup: ## hybrid-african profile: download ears, Omni CTC v2 (AFRICAN_OMNI=1b|3b|300m), AfriqueQwen + tool LoRA, AfricaTTS; TALKER=phonemes: + the phoneme talker
	$(HYBRID_PYTHON) hybrid/scripts/setup_african.py --omni $(AFRICAN_OMNI) --hf-home $(HYBRID_HF_HOME) --env-file $(AFRICAN_ENV) \
		$(if $(filter phonemes-africa,$(AFRICAN_TALKER_MODE)),--phonemes)
	@if [ "$(E2E_SAMPLES)" = 1 ]; then $(HYBRID_PYTHON) hybrid/scripts/fetch_e2e_samples.py --part african --out "$(E2E_DIR)"; fi
hybrid-african-plan: ## hybrid-african profile: what hybrid-african-setup would download, with sizes (nothing downloaded)
	$(HYBRID_PYTHON) hybrid/scripts/setup_african.py --omni $(AFRICAN_OMNI) --hf-home $(HYBRID_HF_HOME) --dry-run \
		$(if $(filter phonemes-africa,$(AFRICAN_TALKER_MODE)),--phonemes)
hybrid-african-serve: ## hybrid-african profile: WebSocket server on :8773 (paths from AFRICAN_ENV, extra server flags in AFRICAN_ARGS)
	set -a; . "$(AFRICAN_ENV)"; set +a; PYTHONPATH="$(CURDIR)/v2/src$${PYTHONPATH:+:$$PYTHONPATH}" $(HYBRID_PYTHON) hybrid/server/serve.py \
		--port 8773 --trace-dir "$(HYBRID_TRACE_DIR)" $(AFRICAN_SERVE_ARGS)
hybrid-african: ## hybrid-african profile (10 African languages): server + web UI on http://127.0.0.1:8787
	set -a; . "$(AFRICAN_ENV)"; set +a; $(MAKE) webui-gpu ENGINE=hybrid WEBUI_PYTHON="$(HYBRID_PYTHON)" \
		HYBRID_SERVE_ARGS="$(AFRICAN_SERVE_ARGS)" WEBUI_ARGS="$(TRACE_DB) $(WEBUI_ARGS)"
test-hybrid-african-e2e: ## hybrid-african profile: store dialogue + scenarios against a running hybrid-african-serve (recorded callers from E2E_DIR when downloaded)
	A="$${HYBRID_AFRICA_SAMPLES:-$${F2_AFRICA_SAMPLES:-$$(for d in hybrid-african frankenstein-v3-african; do test -s "$(E2E_DIR)/$$d/manifest.json" && { echo "$(E2E_DIR)/$$d"; break; }; done)}}"; \
	U="$${HYBRID_AFRICA_E2E_URL:-$${F2_AFRICA_E2E_URL:-ws://127.0.0.1:8773/v1/session}}"; \
	HYBRID_AFRICA_SAMPLES="$$A" HYBRID_AFRICA_E2E_URL="$$U" HYBRID_AFRICA_SCEN_URL="$$U" $(HYBRID_PYTHON) -m pytest -q -s \
		hybrid/tests/gpu/test_africa_dialogue_e2e.py hybrid/tests/gpu/test_africa_scenarios_e2e.py --gpu
e2e-samples: ## download the recorded e2e caller lines (PART=multi|african|all; v2|v3 still work) to E2E_DIR
	$(HYBRID_PYTHON) hybrid/scripts/fetch_e2e_samples.py --part $${PART:-all} --out "$(E2E_DIR)"
traces: ## the hybrid server's trace store: sessions; SESSION=<id suffix> for a timeline, SPANS=1 for durations
	$(HYBRID_PYTHON) -m hybrid.obs "$(HYBRID_TRACE_DIR)/f2_traces.sqlite" $(if $(SESSION),--session $(SESSION)) \
		$(if $(SPANS),--spans)
test-engine: ## unit tests of the hybrid engine (both profiles): pure Python + numpy, no torch / GPU / weights (what CI runs)
	$(HYBRID_PYTHON) -m pytest -q hybrid/tests
test-engine-torch: ## the same + the torch CPU tests on tiny random weights
	$(HYBRID_PYTHON) -m pytest -q hybrid/tests --torch
hybrid-multi-lang-suite: ## hybrid-multi profile language suite (opt-in, GPU): talker, LLM and e2e per language in HYBRID_LANGS
	set -a; . "$(MULTI_ENV)"; set +a; PYTHONPATH="$(CURDIR)/v2/src" HF_HUB_OFFLINE=1 $(HYBRID_PYTHON) hybrid/lab/lang_suite.py \
		--langs "$(HYBRID_LANGS)" --out "$(HYBRID_TRACE_DIR)/lang-suite-$$(date +%Y%m%d-%H%M%S)" $(MULTI_ARGS)
test-hybrid-multi-gpu: ## hybrid-multi profile: unit tests + GPU smoke tests on the real models (after hybrid-multi-setup)
	set -a; . "$(MULTI_ENV)"; set +a; PYTHONPATH="$(CURDIR)/v2/src" HF_HUB_OFFLINE=1 $(HYBRID_PYTHON) -m pytest -q \
		hybrid/tests --gpu
soak: ## latency + memory under repeated load, one server per talker config (opt-in, GPU; CONFIGS, CASES=CxK,..., ROUNDS)
	CONFIGS="$(CONFIGS)" CASES="$(CASES)" ROUNDS="$(ROUNDS)" HYBRID_PYTHON=$(HYBRID_PYTHON) bash hybrid/lab/soak.sh
smoke: ## GPU gate of a machine (~5 min, run it first): pinned environment, server READY, /health, 1 then 8 sessions, alive after (PROFILE=hybrid-multi|hybrid-african, TALKER=phonemes)
	PROFILE=$(or $(PROFILE),hybrid-multi) TALKER=$(TALKER) HYBRID_PYTHON=$(HYBRID_PYTHON) bash hybrid/lab/smoke.sh
test-hybrid-multi-e2e: ## hybrid-multi profile end to end per language from the recorded callers (HYBRID_E2E_LANGS=it,de to pick)
	set -a; . "$(MULTI_ENV)"; set +a; HYBRID_E2E_LANGS="$${HYBRID_E2E_LANGS:-$${F2_E2E_LANGS:-$(call envv,LANGS)}}" HYBRID_E2E=1 \
		PYTHONPATH="$(CURDIR)/v2/src" \
		HYBRID_SAMPLES="$${HYBRID_SAMPLES:-$${F2_SAMPLES:-$$(for d in hybrid-multi frankenstein-v2; do test -s "$(E2E_DIR)/$$d/manifest.json" && { echo "$(E2E_DIR)/$$d"; break; }; done)}}" \
		HF_HUB_OFFLINE=1 $(HYBRID_PYTHON) -m pytest -q -s hybrid/tests/gpu/test_e2e_samples.py --gpu
# the old names (Frankenstein v2 = hybrid-multi, v3 = hybrid-african)
f2-setup: hybrid-multi-setup
f2-plan: hybrid-multi-plan
f2-serve: hybrid-multi-serve
f2-webui f2: hybrid-multi
f3-setup: hybrid-african-setup
f3-plan: hybrid-african-plan
f3-serve: hybrid-african-serve
f3: hybrid-african
test-f3-e2e: test-hybrid-african-e2e
f2-traces: traces
test-f2: test-engine
test-f2-torch: test-engine-torch
f2-lang-suite: hybrid-multi-lang-suite
test-f2-gpu: test-hybrid-multi-gpu
test-f2-e2e: test-hybrid-multi-e2e

demo: ## one session, one item (ITEM=t02 order lookup; try q03, t13, s05): agent text, tool calls, ASR, combined.wav
	$(M) demo $(ITEM)
e2e-fc: ## single-session tool-call suite: lookups, not-found, correction mid-call, follow-up, consecutive calls
	$(M) e2e-fc
e2e-corpus: ## single-session full corpus (40 items: reasoning, small talk, tools) + ASR + score (~30 min)
	$(M) e2e-corpus
multi: ## 4 concurrent sessions: without tools and mixed (2 with tool calls); round latency, isolation, calls
	$(M) multi $(GROUP)
multi-notools: ## 4 concurrent sessions, no tool calls
	$(M) multi m4_notools
multi-mixed: ## 4 concurrent sessions, two of them make a tool call
	$(M) multi m4_mixed
custom: ## custom scenario + persona prompt (default: v2/eval/examples/furniture_store*); SPEC=... MSG=... to change
	$(M) custom $(SPEC) $(MSG)

serve: ## realtime WebSocket server on :8765 (one session at a time); stop with Ctrl-C
	ARGS="$(V2_SERVE_ARGS)" $(M) serve

INT4_PACK ?= $(HOME)/mynah-s2s/artifacts/voicechat-int4.safetensors
INT4_ARGS ?=
int4-pack: ## export offline native INT4 bundle + JSON manifest (INT4_ARGS=...)
	ARGS="$(INT4_ARGS)" $(M) int4-pack "$(INT4_PACK)"

W8_PACK ?= $(HOME)/mynah-s2s/artifacts/voicechat-w8.safetensors
W8_ARGS ?=
w8-pack: ## export offline per-channel Q8 bundle + JSON manifest (W8_ARGS=...)
	ARGS="$(W8_ARGS)" $(M) w8-pack "$(W8_PACK)"

WEBUI_ARGS ?=
WEBUI_GPU_LOG ?= /tmp/mynah-v2-webui-gpu.log
WEBUI_PYTHON ?= $(if $(wildcard $(HOME)/mynah-s2s/.venv-v2/bin/python),$(HOME)/mynah-s2s/.venv-v2/bin/python,python3)
WEBUI_PROFILE ?= demo
WEBUI_GPU_PROFILE ?= int4
WEBUI_AUDIO_ROOT ?= $(HOME)/mynah-s2s/data/agent
# The WebUI path targets the measured lower-latency INT4 configuration by default.
# Direct `make serve` remains BF16 unless the caller explicitly passes --int4.
V2_SERVE_ARGS ?= --int4 --cudnn-benchmark
# ENGINE=frankenstein: the Frankenstein engine (streaming ASR + Thinker as timing shell + text LLM + talker) behind
# the same WebSocket protocol, from frankenstein/ in this tree (FRANK_DIR); FRANK_SERVE_ARGS = its model paths
# (see frankenstein/server/serve.py: --lab-scripts, --nano-dir, --flash-python, --flash-harness, --flash-root, ...). The UI's LANGUAGE / VOICE selectors are honoured by this engine only.
ENGINE ?= voicechat
FRANK_DIR ?= $(CURDIR)
FRANK_PORT ?= 8771
FRANK_SERVE_ARGS ?=
# ENGINE=hybrid (old name: frankenstein2): the hybrid engine, both profiles (ears + LLM with tools + talker), from
# hybrid/ (HYBRID_SERVE_ARGS = its model paths and profile flags, see hybrid/server/build.py).
HYBRID_PORT ?= 8772
HYBRID_SERVE_ARGS ?=
ifeq ($(ENGINE),frankenstein)
WEBUI_SERVE_CMD = cd $(FRANK_DIR) && PYTHONPATH=$(FRANK_DIR)/v2/src $(WEBUI_PYTHON) frankenstein/server/serve.py --port $(FRANK_PORT) $(FRANK_SERVE_ARGS)
WEBUI_V2_WS = ws://127.0.0.1:$(FRANK_PORT)/v1/session
else ifneq ($(filter hybrid frankenstein2,$(ENGINE)),)
WEBUI_SERVE_CMD = cd $(FRANK_DIR) && PYTHONPATH=$(FRANK_DIR)/v2/src$${PYTHONPATH:+:$$PYTHONPATH} $(WEBUI_PYTHON) hybrid/server/serve.py --port $(HYBRID_PORT) --trace-dir "$(HYBRID_TRACE_DIR)" $(HYBRID_SERVE_ARGS)
WEBUI_V2_WS = ws://127.0.0.1:$(HYBRID_PORT)/v1/session
else
WEBUI_SERVE_CMD = ARGS="$(V2_SERVE_ARGS)" $(M) serve
WEBUI_V2_WS = ws://127.0.0.1:8765/v1/session
endif
webui: ## local HTML5 UI + Python bridge on http://127.0.0.1:8787 (no Node.js)
	@if command -v uv >/dev/null 2>&1; then uv run --project webui --no-sync python webui/server.py --profile $(WEBUI_PROFILE) --audio-root "$(WEBUI_AUDIO_ROOT)" $(WEBUI_ARGS); else $(WEBUI_PYTHON) webui/server.py --profile $(WEBUI_PROFILE) --audio-root "$(WEBUI_AUDIO_ROOT)" $(WEBUI_ARGS); fi
webui-gpu: ## start the V2 GPU server and the web UI together; stop both with Ctrl-C
	@set -e; \
	( $(WEBUI_SERVE_CMD) ) >$(WEBUI_GPU_LOG) 2>&1 & gpu_pid=$$!; \
	trap 'kill $$gpu_pid 2>/dev/null || true' EXIT INT TERM; \
	until grep -q '^READY' $(WEBUI_GPU_LOG); do \
		kill -0 $$gpu_pid 2>/dev/null || { tail -40 $(WEBUI_GPU_LOG); exit 1; }; \
		sleep 2; \
	done; \
	if command -v uv >/dev/null 2>&1; then uv run --project webui --extra gpu python webui/server.py --v2-ws $(WEBUI_V2_WS) --engine $(ENGINE) --profile $(WEBUI_GPU_PROFILE) --audio-root "$(WEBUI_AUDIO_ROOT)" $(WEBUI_ARGS); else $(WEBUI_PYTHON) webui/server.py --v2-ws $(WEBUI_V2_WS) --engine $(ENGINE) --profile $(WEBUI_GPU_PROFILE) --audio-root "$(WEBUI_AUDIO_ROOT)" $(WEBUI_ARGS); fi
voicechat: webui-gpu ## voicechat profile (English, one 11B model): GPU server + web UI, same as webui-gpu
client: ## stream a WAV to the server at real-time pace: make client WAV=path/to.wav
	$(M) client $(WAV)
ws-check: ## non-interactive server + client round trip on one corpus item (WS_ITEM=q03 by default); fails on dropped audio / no answer
	$(M) ws-check $(WS_ITEM)
asr: ## evaluation ASR of a run directory: make asr DIR=...
	$(M) asr $(DIR)
score: ## score a corpus run directory: make score DIR=...
	$(M) score $(DIR)

reproduce: ## installs missing TTS/ASR, then CPU+GPU tests, corpus, demo, tool calls, multi-session, custom, server (~1.5 h)
	@$(M) doctor
	$(M) extras
	$(M) test-cpu
	$(M) test-gpu
	$(M) corpus
	$(M) demo
	$(M) e2e-fc
	$(M) multi
	$(M) custom
	$(M) ws-check
