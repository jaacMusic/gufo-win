package main

// Flag schema for `gufo serve llm`, mirrored 1:1 from `gufo serve llm --help`
// (see src/cli/serve/serve.cpp and src/cli/sampling_options.hpp). The launch
// form defaults come from this table and buildArgs() turns it into the
// command line. Empty values pass nothing: engine defaults win.

type Field struct {
	ID     string   `json:"id"`
	Flag   string   `json:"flag,omitempty"`
	OnFlag string   `json:"off,omitempty"` // on/off pairs: value "off" passes this
	Type   string   `json:"type"`          // bool | int | num | text | path | enum | multiline
	Opts   []string `json:"opts,omitempty"`
	Sec    string   `json:"sec"`
	Phase  string   `json:"phase"` // "serve" (before `llm`) or "llm"
	Help   string   `json:"help"`
	Def    string   `json:"def,omitempty"`
}

var flagFields = []Field{
	// ---- server (serve level) ----
	{"host", "--host", "", "text", nil, "Connection", "serve", "Bind address (0.0.0.0 = reachable from the LAN).", "0.0.0.0"},
	{"port", "--port", "", "int", nil, "Connection", "serve", "TCP port for the OpenAI-compatible API.", "8888"},
	{"apiKey", "--api-key", "", "text", nil, "Connection", "serve", "API key clients must send (empty = none).", ""},
	{"sessions", "--sessions", "", "int", nil, "Connection", "serve", "Number of parallel session slots.", ""},
	{"maxConnections", "--max-connections", "", "int", nil, "Connection", "serve", "Maximum concurrent connections.", ""},
	{"maxRequestBytes", "--max-request-bytes", "", "int", nil, "Connection", "serve", "Maximum request body size in bytes.", ""},
	{"verbose", "--verbose", "", "bool", nil, "Connection", "serve", "Verbose logging.", ""},

	// ---- model (llm level) ----
	{"model", "--model", "", "path", nil, "Model", "llm", "Model .gguf (or sharded dir) to serve.", ""},
	{"servedName", "--served-model-name", "", "text", nil, "Model", "llm", "Public API model ID.", ""},
	{"mmproj", "--mmproj", "", "path", nil, "Model", "llm", "Vision projector .gguf.", ""},
	{"context", "--context", "", "int", nil, "Model", "llm", "Context size (0 = native).", "131072"},
	{"prefillBatch", "--prefill-batch", "", "int", nil, "Model", "llm", "Prefill batch size.", ""},

	// ---- sampling defaults (llm level) ----
	{"maxTokens", "--max-tokens", "", "int", nil, "Sampling", "llm", "Default max output tokens (-1 = context).", ""},
	{"temperature", "--temperature", "", "num", nil, "Sampling", "llm", "Default temperature.", ""},
	{"topK", "--top-k", "", "int", nil, "Sampling", "llm", "Default top-k.", ""},
	{"topP", "--top-p", "", "num", nil, "Sampling", "llm", "Default top-p.", ""},
	{"minP", "--min-p", "", "num", nil, "Sampling", "llm", "Default min-p.", ""},
	{"minKeep", "--min-keep", "", "int", nil, "Sampling", "llm", "Minimum tokens kept by min-p.", ""},
	{"seed", "--seed", "", "int", nil, "Sampling", "llm", "Random seed (-1 = random).", ""},
	{"repeatPenalty", "--repeat-penalty", "", "num", nil, "Sampling", "llm", "Default repeat penalty.", ""},
	{"repeatLastN", "--repeat-last-n", "", "int", nil, "Sampling", "llm", "Tokens considered by the repeat penalty.", ""},
	{"freqPenalty", "--frequency-penalty", "", "num", nil, "Sampling", "llm", "Default frequency penalty.", ""},
	{"presPenalty", "--presence-penalty", "", "num", nil, "Sampling", "llm", "Default presence penalty.", ""},

	// ---- reasoning (llm level) ----
	{"think", "--think", "", "enum", []string{"", "on", "off", "auto"}, "Reasoning", "llm", "Thinking mode for reasoning models.", ""},
	{"reasoningEffort", "--reasoning-effort", "", "enum", []string{"", "auto", "minimal", "low", "medium", "high", "xhigh", "max"}, "Reasoning", "llm", "Reasoning effort.", ""},
	{"preserveThinking", "--preserve-thinking", "", "enum", []string{"", "on", "off", "auto"}, "Reasoning", "llm", "Keep prior reasoning turns in context.", ""},

	// ---- speculative decoding (llm level) ----
	{"speculative", "--speculative", "", "enum", []string{"", "off", "mtp", "dflash2", "dspark"}, "Speculative", "llm", "Speculative decoding mode.", ""},
	{"mtpModel", "--mtp-model", "", "path", nil, "Speculative", "llm", "MTP draft weights (.gguf).", ""},
	{"mtpPolicy", "--mtp-policy", "", "enum", []string{"", "length", "survival"}, "Speculative", "llm", "MTP acceptance policy.", ""},
	{"mtpDraftVocab", "--mtp-draft-vocab", "", "enum", []string{"", "full", "latin"}, "Speculative", "llm", "MTP draft vocabulary.", ""},
	{"dflashModel", "--dflash-model", "", "path", nil, "Speculative", "llm", "DFlash2 draft model (.gguf).", ""},
	{"dsparkModel", "--dspark-model", "", "path", nil, "Speculative", "llm", "DSpark draft model (.gguf).", ""},
	{"draftTokens", "--draft-tokens", "", "int", nil, "Speculative", "llm", "Maximum tokens drafted per step.", ""},
	{"minDraftTokens", "--min-draft-tokens", "", "int", nil, "Speculative", "llm", "Minimum drafted tokens before fallback.", ""},
	{"draftPolicy", "--draft-policy", "", "enum", []string{"", "fixed", "adaptive"}, "Speculative", "llm", "Draft length policy.", ""},
	{"promptLookup", "--prompt-lookup", "", "bool", nil, "Speculative", "llm", "Enable prompt-lookup drafting.", ""},

	// ---- scheduling (llm level) ----
	{"prefillChunk", "--prefill-chunk", "", "int", nil, "Scheduling", "llm", "Prefill chunk size in tokens.", ""},
	{"maxPending", "--max-pending", "", "int", nil, "Scheduling", "llm", "Maximum queued requests.", ""},
	{"maxPendingPerClient", "--max-pending-per-client", "", "int", nil, "Scheduling", "llm", "Queue limit per client.", ""},
	{"requestTimeoutMs", "--request-timeout-ms", "", "int", nil, "Scheduling", "llm", "Server-side request timeout in ms.", ""},
	{"maxOutputBytes", "--max-output-bytes", "", "int", nil, "Scheduling", "llm", "Output size limit per request in bytes.", ""},
	{"maxBufferedOutputBytes", "--max-buffered-output-bytes", "", "int", nil, "Scheduling", "llm", "Buffered streaming output per request in bytes.", ""},
	{"maxBufferedOutputTotal", "--max-buffered-output-total", "", "int", nil, "Scheduling", "llm", "Total buffered streaming output in bytes.", ""},

	// ---- cache (llm level) ----
	{"cacheDisk", "--cache-disk", "", "path", nil, "Cache", "llm", "Disk cache directory.", ""},
	{"cacheDiskBytes", "--cache-disk-bytes", "", "int", nil, "Cache", "llm", "Disk cache size in bytes.", ""},
	{"cacheDiskStagingBytes", "--cache-disk-staging-bytes", "", "int", nil, "Cache", "llm", "Disk cache staging size in bytes.", ""},
	{"cacheRamGb", "--cache-ram-gb", "", "int", nil, "Cache", "llm", "RAM cache size in GiB (0 = 75% of total RAM minus current usage).", ""},

	// ---- free-form catch-all ----
	{"extra", "", "", "text", nil, "Extra args", "llm", "Raw flags appended to the command line.", ""},
}
