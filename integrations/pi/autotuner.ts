/**
 * Dynamic AutoTuner provider + live LoRA hot-swap helper for Pi.
 *
 * Install this file under ~/.pi/agent/extensions/autotuner.ts, enable
 * AutoTuner's External control API, then /reload Pi. The extension discovers
 * the current GGUF catalogue and sends each request through AutoTuner's
 * authenticated loopback gateway; selecting a different model therefore
 * performs one serialized stop/configure/start/health-check transition, while
 * `/lora` toggles or scales preloaded LoRA adapters live without reloading.
 *
 * Credential discovery order (first hit wins):
 *   1. AUTOTUNER_API_URL / AUTOTUNER_API_KEY
 *   2. AUTOTUNER_CONTROL_API_PORT / AUTOTUNER_CONTROL_API_KEY
 *   3. <AUTOTUNER_DATA_DIR|~/.autotuner>/control_api.json (AutoTuner >= 5.3.9)
 *   4. <AUTOTUNER_DATA_DIR|~/.autotuner>/autotuner_settings.json (legacy regex scan)
 *   5. http://127.0.0.1:1233 without a key (provider stays empty)
 */

import type {
  ExtensionAPI,
  ProviderModelConfig,
} from "@earendil-works/pi-coding-agent";
import { open, readFile, stat } from "node:fs/promises";
import { request as httpRequest, type IncomingMessage } from "node:http";
import { homedir } from "node:os";
import { join } from "node:path";

interface Discovery {
  port?: number;
  token?: string;
  enabled?: boolean;
}

interface AutoTunerModel {
  id: string;
  name?: string;
  context_window?: number;
  max_tokens?: number;
  reasoning?: boolean;
  input?: unknown;
}

interface AutoTunerStatus {
  status?: string;
  managed_by?: "api" | "manual" | null;
  active_model?: string | null;
  loading_model?: string | null;
  ready?: boolean;
  alias?: string | null;
}

interface ModelList {
  data?: unknown;
}

interface LoraAdapter {
  id: number;
  filename?: string;
  name?: string;
  path?: string;
  scale: number;
  active?: boolean;
}

interface LoraSnapshot {
  model_id?: string;
  adapters?: LoraAdapter[];
  count?: number;
  active_count?: number;
}

const PROVIDER_ID = "autotuner";
const DEFAULT_PORT = 1233;
const MAX_CATALOGUE_BYTES = 4 * 1024 * 1024;
const MAX_SIDECAR_BYTES = 64 * 1024;
const MAX_SETTINGS_SCAN_BYTES = 8 * 1024 * 1024;
const COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

function dataDir(): string {
  return process.env.AUTOTUNER_DATA_DIR?.trim() || join(homedir(), ".autotuner");
}

function validPort(value: unknown): number | undefined {
  const port = Number(value);
  return Number.isInteger(port) && port >= 1024 && port <= 65535
    ? port
    : undefined;
}

function validToken(value: unknown): string | undefined {
  return typeof value === "string" && value.trim().length >= 16
    ? value.trim()
    : undefined;
}

async function readSidecar(): Promise<Discovery> {
  try {
    const path = join(dataDir(), "control_api.json");
    const info = await stat(path);
    if (!info.isFile() || info.size > MAX_SIDECAR_BYTES) return {};
    const value: unknown = JSON.parse(await readFile(path, "utf8"));
    if (!value || typeof value !== "object") return {};
    const doc = value as Record<string, unknown>;
    return {
      enabled: doc.enabled === true,
      port: validPort(doc.port),
      token: doc.enabled === true ? validToken(doc.token) : undefined,
    };
  } catch {
    return {};
  }
}

async function scanLegacySettings(): Promise<Discovery> {
  const path = join(dataDir(), "autotuner_settings.json");
  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    const info = await stat(path);
    if (!info.isFile()) return {};
    handle = await open(path, "r");
    const size = Math.min(info.size, MAX_SETTINGS_SCAN_BYTES);
    const buffer = Buffer.alloc(size);
    const { bytesRead } = await handle.read(buffer, 0, size, 0);
    const text = buffer.subarray(0, bytesRead).toString("utf8");
    const port = /"control_api_port"\s*:\s*(\d{4,5})/.exec(text);
    const token = /"control_api_token"\s*:\s*"([^"\\]{16,512})"/.exec(text);
    return {
      port: validPort(port?.[1]),
      token: validToken(token?.[1]),
    };
  } catch {
    return {};
  } finally {
    await handle?.close().catch(() => undefined);
  }
}

function normalizeRoot(value: string): string {
  const parsed = new URL(value);
  if (parsed.protocol !== "http:") {
    throw new Error(
      "AUTOTUNER_API_URL must use http on the local loopback interface",
    );
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (host !== "127.0.0.1" && host !== "localhost" && host !== "::1") {
    throw new Error("AUTOTUNER_API_URL must point to a loopback address");
  }
  parsed.username = "";
  parsed.password = "";
  parsed.search = "";
  parsed.hash = "";
  parsed.pathname = parsed.pathname.replace(/\/+$/, "").replace(/\/v1$/, "");
  return parsed.toString().replace(/\/$/, "");
}

function parseInputModalities(raw: unknown): ("text" | "image")[] {
  if (!Array.isArray(raw)) return ["text"];
  const filtered = raw.filter(
    (value): value is "text" | "image" =>
      value === "text" || value === "image",
  );
  return filtered.length > 0 ? filtered : ["text"];
}

function clampContextWindow(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(1024, Math.floor(value))
    : 8192;
}

function clampMaxTokens(value: unknown, contextWindow: number): number {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.max(256, Math.min(contextWindow, Math.floor(value)));
  }
  return Math.max(256, Math.min(16384, Math.floor(contextWindow / 2)));
}

function mapModel(raw: unknown): ProviderModelConfig | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const model = raw as AutoTunerModel;
  if (typeof model.id !== "string" || !model.id) return undefined;
  const contextWindow = clampContextWindow(model.context_window);
  const supportsReasoning = model.reasoning === true;
  return {
    id: model.id,
    name:
      typeof model.name === "string" && model.name ? model.name : model.id,
    reasoning: supportsReasoning,
    input: parseInputModalities(model.input),
    cost: COST,
    contextWindow,
    maxTokens: clampMaxTokens(model.max_tokens, contextWindow),
    compat: {
      supportsDeveloperRole: false,
      supportsReasoningEffort: supportsReasoning,
      supportsUsageInStreaming: true,
      supportsStrictMode: false,
      maxTokensField: "max_tokens",
    },
  };
}

function readJsonResponse<T>(
  response: IncomingMessage,
  destroy: (error: Error) => void,
  finish: (error?: Error, value?: T) => void,
): void {
  const chunks: Buffer[] = [];
  let size = 0;
  response.on("data", (chunk: Buffer) => {
    size += chunk.length;
    if (size > MAX_CATALOGUE_BYTES) {
      destroy(new Error("AutoTuner response exceeded size limit"));
      return;
    }
    chunks.push(chunk);
  });
  response.on("end", () => {
    const status = response.statusCode ?? 0;
    const text = Buffer.concat(chunks).toString("utf8");
    if (status < 200 || status >= 300) {
      finish(new Error(`AutoTuner API failed with HTTP ${status}: ${text}`));
      return;
    }
    try {
      finish(undefined, JSON.parse(text || "{}") as T);
    } catch {
      finish(new Error("AutoTuner returned invalid JSON"));
    }
  });
  response.on("aborted", () =>
    finish(new Error("AutoTuner response was interrupted")),
  );
  response.on("error", (error) => finish(error));
}

function requestJson<T>(
  url: string,
  token: string,
  signal: AbortSignal,
  method: "GET" | "POST" = "GET",
  body?: unknown,
): Promise<T> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (error?: Error, value?: T) => {
      if (settled) return;
      settled = true;
      signal.removeEventListener("abort", onAbort);
      if (error) reject(error);
      else resolve((value ?? {}) as T);
    };
    const encoded = body === undefined ? undefined : Buffer.from(JSON.stringify(body), "utf8");
    const headers: Record<string, string> = {
      Authorization: `Bearer ${token}`,
      Accept: "application/json",
      Connection: "close",
    };
    if (encoded !== undefined) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = String(encoded.length);
    }
    const request = httpRequest(url, { method, headers }, (response) =>
      readJsonResponse(response, (err) => request.destroy(err), finish),
    );
    const onAbort = () => request.destroy(new Error("AutoTuner request aborted"));
    signal.addEventListener("abort", onAbort, { once: true });
    request.setTimeout(5000, () =>
      request.destroy(new Error("AutoTuner request timed out")),
    );
    request.on("error", (error) => finish(error));
    if (signal.aborted) onAbort();
    else if (encoded !== undefined) request.end(encoded);
    else request.end();
  });
}

async function fetchModels(
  root: string,
  token: string,
  signal: AbortSignal,
): Promise<ProviderModelConfig[]> {
  const payload = await requestJson<ModelList>(`${root}/v1/models`, token, signal);
  if (!Array.isArray(payload.data) || payload.data.length > 10_000) {
    throw new Error("AutoTuner returned an invalid model catalogue");
  }
  return payload.data
    .map(mapModel)
    .filter((model): model is ProviderModelConfig => model !== undefined);
}

async function fetchStatus(
  root: string,
  token: string,
  signal: AbortSignal,
): Promise<AutoTunerStatus> {
  return requestJson<AutoTunerStatus>(`${root}/api/v1/status`, token, signal);
}

function hasExplicitCliModelArg(argv: readonly string[] = process.argv): boolean {
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i] ?? "";
    if (arg === "--model" || arg.startsWith("--model=")) return true;
  }
  return false;
}

async function resolveConnection(): Promise<{
  root: string;
  token: string;
  enabled?: boolean;
}> {
  const envPort = validPort(process.env.AUTOTUNER_CONTROL_API_PORT?.trim());
  const envToken =
    validToken(process.env.AUTOTUNER_API_KEY) ??
    validToken(process.env.AUTOTUNER_CONTROL_API_KEY);
  let discovered: Discovery = {};
  if (envPort === undefined || envToken === undefined) {
    discovered = await readSidecar();
    if (discovered.token === undefined && discovered.enabled !== false) {
      const legacy = await scanLegacySettings();
      discovered = {
        enabled: discovered.enabled,
        port: discovered.port ?? legacy.port,
        token: legacy.token,
      };
    }
  }
  const port = envPort ?? discovered.port ?? DEFAULT_PORT;
  const root = normalizeRoot(
    process.env.AUTOTUNER_API_URL?.trim() || `http://127.0.0.1:${port}`,
  );
  return { root, token: envToken ?? discovered.token ?? "", enabled: discovered.enabled };
}

function formatLoraList(snap: LoraSnapshot): string {
  const adapters = snap.adapters ?? [];
  if (adapters.length === 0) return "No LoRA adapters are loaded on the active server.";
  return adapters
    .map(
      (a) =>
        `#${a.id} ${a.filename ?? a.name ?? "adapter"}  scale=${a.scale.toFixed(2)}  ${
          a.active ? "[active]" : "[preloaded]"
        }`,
    )
    .join("\n");
}

function buildLoraPatch(args: string[]): unknown {
  const cmd = (args[0] ?? "").toLowerCase();
  if (cmd === "clear" || cmd === "none" || cmd === "off-all") {
    return { disable_all: true };
  }
  if ((cmd === "on" || cmd === "off" || cmd === "scale") && args[1]) {
    const scale = cmd === "off" ? 0 : Number(args[2] ?? "1");
    const sel = args[1];
    const entry = /^\d+$/.test(sel)
      ? { id: Number(sel), scale }
      : { name: sel, scale };
    return { adapters: [entry], merge: true };
  }
  return undefined;
}

export default async function (pi: ExtensionAPI) {
  const { root, token, enabled } = await resolveConnection();

  let models: ProviderModelConfig[] = [];
  if (token.length >= 16) {
    try {
      models = await fetchModels(root, token, new AbortController().signal);
    } catch (error) {
      console.warn(
        `[AutoTuner] Dynamic model discovery is not ready: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
  } else {
    const msg =
      enabled === false
        ? "[AutoTuner] The External control API is disabled. Enable it in AutoTuner Settings, then /reload Pi."
        : "[AutoTuner] No API key found. Enable External control API in AutoTuner Settings, then /reload Pi.";
    console.warn(msg);
  }

  pi.registerProvider(PROVIDER_ID, {
    name: "AutoTuner",
    baseUrl: `${root}/v1`,
    apiKey: token.length >= 16 ? token : "autotuner-not-configured",
    authHeader: true,
    api: "openai-completions",
    models,
    async refreshModels({ signal }) {
      if (token.length < 16) return [];
      return fetchModels(root, token, signal);
    },
  });

  if (typeof pi.on === "function") {
    pi.on("session_start", async (event, ctx) => {
      if (token.length < 16 || !ctx.hasUI) return;
      if (process.env.AUTOTUNER_AUTO_SELECT_ACTIVE?.trim() === "0") return;
      const reason = (event as { reason?: string } | undefined)?.reason;
      if (reason !== "startup" && reason !== "new") return;
      if (reason === "startup" && hasExplicitCliModelArg()) return;
      if (ctx.model?.provider === PROVIDER_ID) return;
      const branch = ctx.sessionManager?.getBranch?.() ?? [];
      if (branch.some((entry) => (entry as { type?: string })?.type === "message")) {
        return;
      }
      try {
        const status = await fetchStatus(root, token, new AbortController().signal);
        const activeId = status.active_model ?? status.loading_model ?? "";
        if (!activeId) return;
        let model = ctx.modelRegistry.find(PROVIDER_ID, activeId);
        if (!model) {
          await ctx.modelRegistry.refresh?.({ providers: [PROVIDER_ID], allowNetwork: false });
          model = ctx.modelRegistry.find(PROVIDER_ID, activeId);
        }
        if (!model) return;
        const ok = await pi.setModel(model);
        if (ok) {
          const origin = status.managed_by === "manual" ? "manual " : "";
          const stateLabel = status.status === "loading" ? "loading" : "active";
          ctx.ui.notify(
            `AutoTuner: using ${origin}${stateLabel} model (${model.name ?? model.id})`,
            "info",
          );
        }
      } catch {
        // AutoTuner may still be starting or stopped; leave Pi's default intact.
      }
    });
  }

  if (typeof pi.registerCommand === "function") {
    pi.registerCommand("lora", {
      description: "Inspect or hot-swap AutoTuner LoRA adapters live",
      async handler(args, ctx) {
        if (token.length < 16) {
          ctx.ui.notify("AutoTuner Control API is not configured.", "warning");
          return;
        }
        const parts = args.trim().split(/\s+/).filter(Boolean);
        const patch = buildLoraPatch(parts);
        const signal = new AbortController().signal;
        try {
          const snap =
            patch === undefined
              ? await requestJson<LoraSnapshot>(`${root}/api/v1/lora-adapters`, token, signal)
              : await requestJson<LoraSnapshot>(`${root}/api/v1/lora-adapters`, token, signal, "POST", patch);
          ctx.ui.notify(formatLoraList(snap), "info");
        } catch (error) {
          ctx.ui.notify(
            `LoRA request failed: ${error instanceof Error ? error.message : String(error)}`,
            "error",
          );
        }
      },
    });
  }
}
