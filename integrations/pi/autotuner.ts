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
  ExtensionContext,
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

interface Connection {
  root: string;
  token: string;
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
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const LORA_CLEAR_COMMANDS = new Set(["clear", "none", "off-all"]);
const LORA_TARGET_COMMANDS = new Set(["on", "off", "scale"]);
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

function hasValidToken(token: string): boolean {
  return token.length >= 16;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function parseSidecarDocument(raw: unknown): Discovery {
  if (!raw || typeof raw !== "object") return {};
  const doc = raw as Record<string, unknown>;
  const enabled = doc.enabled === true;
  return {
    enabled,
    port: validPort(doc.port),
    token: enabled ? validToken(doc.token) : undefined,
  };
}

async function readSidecar(): Promise<Discovery> {
  try {
    const path = join(dataDir(), "control_api.json");
    const info = await stat(path);
    if (!info.isFile() || info.size > MAX_SIDECAR_BYTES) return {};
    return parseSidecarDocument(JSON.parse(await readFile(path, "utf8")));
  } catch {
    return {};
  }
}

function parseLegacySettingsText(text: string): Discovery {
  const port = /"control_api_port"\s*:\s*(\d{4,5})/.exec(text);
  const token = /"control_api_token"\s*:\s*"([^"\\]{16,512})"/.exec(text);
  return {
    port: validPort(port?.[1]),
    token: validToken(token?.[1]),
  };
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
    return parseLegacySettingsText(buffer.subarray(0, bytesRead).toString("utf8"));
  } catch {
    return {};
  } finally {
    await handle?.close().catch(() => undefined);
  }
}

function assertLoopbackUrl(parsed: URL): void {
  if (parsed.protocol !== "http:") {
    throw new Error(
      "AUTOTUNER_API_URL must use http on the local loopback interface",
    );
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (!LOOPBACK_HOSTS.has(host)) {
    throw new Error("AUTOTUNER_API_URL must point to a loopback address");
  }
}

function normalizeRoot(value: string): string {
  const parsed = new URL(value);
  assertLoopbackUrl(parsed);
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

function resolveModelName(model: AutoTunerModel): string {
  return typeof model.name === "string" && model.name ? model.name : model.id;
}

function buildProviderModel(model: AutoTunerModel): ProviderModelConfig {
  const contextWindow = clampContextWindow(model.context_window);
  const supportsReasoning = model.reasoning === true;
  return {
    id: model.id,
    name: resolveModelName(model),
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

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}

function extractAutoTunerModel(raw: unknown): AutoTunerModel | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const candidate = raw as AutoTunerModel;
  return isNonEmptyString(candidate.id) ? candidate : undefined;
}

function mapModel(raw: unknown): ProviderModelConfig | undefined {
  const model = extractAutoTunerModel(raw);
  return model ? buildProviderModel(model) : undefined;
}

function isHttpSuccess(status: number): boolean {
  return status >= 200 && status < 300;
}

function parseJsonBody<T>(text: string): T {
  return JSON.parse(text || "{}") as T;
}

function finalizeJsonResponse<T>(
  status: number,
  text: string,
  finish: (error?: Error, value?: T) => void,
): void {
  if (!isHttpSuccess(status)) {
    finish(new Error(`AutoTuner API failed with HTTP ${status}: ${text}`));
    return;
  }
  try {
    finish(undefined, parseJsonBody<T>(text));
  } catch {
    finish(new Error("AutoTuner returned invalid JSON"));
  }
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
    finalizeJsonResponse(
      response.statusCode ?? 0,
      Buffer.concat(chunks).toString("utf8"),
      finish,
    );
  });
  response.on("aborted", () =>
    finish(new Error("AutoTuner response was interrupted")),
  );
  response.on("error", (error) => finish(error));
}

function buildRequestHeaders(
  token: string,
  encoded?: Buffer,
): Record<string, string> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${token}`,
    Accept: "application/json",
    Connection: "close",
  };
  if (encoded !== undefined) {
    headers["Content-Type"] = "application/json";
    headers["Content-Length"] = String(encoded.length);
  }
  return headers;
}

function sendHttpPayload(
  request: ReturnType<typeof httpRequest>,
  signal: AbortSignal,
  onAbort: () => void,
  encoded?: Buffer,
): void {
  if (signal.aborted) {
    onAbort();
    return;
  }
  request.end(encoded);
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
    const encoded =
      body === undefined ? undefined : Buffer.from(JSON.stringify(body), "utf8");
    const headers = buildRequestHeaders(token, encoded);
    const request = httpRequest(url, { method, headers }, (response) =>
      readJsonResponse(response, (err) => request.destroy(err), finish),
    );
    const onAbort = () => request.destroy(new Error("AutoTuner request aborted"));
    signal.addEventListener("abort", onAbort, { once: true });
    request.setTimeout(5000, () =>
      request.destroy(new Error("AutoTuner request timed out")),
    );
    request.on("error", (error) => finish(error));
    sendHttpPayload(request, signal, onAbort, encoded);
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

function isCliModelFlag(arg: string): boolean {
  return arg === "--model" || arg.startsWith("--model=");
}

function hasExplicitCliModelArg(argv: readonly string[] = process.argv): boolean {
  return argv.some((arg) => isCliModelFlag(arg));
}

async function discoverFromDisk(): Promise<Discovery> {
  const discovered = await readSidecar();
  if (discovered.token !== undefined || discovered.enabled === false) {
    return discovered;
  }
  const legacy = await scanLegacySettings();
  return {
    enabled: discovered.enabled,
    port: discovered.port ?? legacy.port,
    token: legacy.token,
  };
}

function readEnvToken(): string | undefined {
  return (
    validToken(process.env.AUTOTUNER_API_KEY) ??
    validToken(process.env.AUTOTUNER_CONTROL_API_KEY)
  );
}

interface EnvOverrides {
  url?: string;
  port?: number;
  token?: string;
}

function readEnvOverrides(): EnvOverrides {
  return {
    url: process.env.AUTOTUNER_API_URL?.trim() || undefined,
    port: validPort(process.env.AUTOTUNER_CONTROL_API_PORT?.trim()),
    token: readEnvToken(),
  };
}

function needsDiskDiscovery(env: EnvOverrides): boolean {
  if (env.token === undefined) return true;
  return env.url === undefined && env.port === undefined;
}

function resolveRootUrl(env: EnvOverrides, discovered: Discovery): string {
  if (env.url) return normalizeRoot(env.url);
  const port = env.port ?? discovered.port ?? DEFAULT_PORT;
  return normalizeRoot(`http://127.0.0.1:${port}`);
}

async function resolveConnection(): Promise<Connection> {
  const env = readEnvOverrides();
  const discovered = needsDiskDiscovery(env) ? await discoverFromDisk() : {};
  return {
    root: resolveRootUrl(env, discovered),
    token: env.token ?? discovered.token ?? "",
    enabled: discovered.enabled,
  };
}

function formatLoraAdapter(adapter: LoraAdapter): string {
  const label = adapter.filename ?? adapter.name ?? "adapter";
  const state = adapter.active ? "[active]" : "[preloaded]";
  return `#${adapter.id} ${label}  scale=${adapter.scale.toFixed(2)}  ${state}`;
}

function formatLoraList(snap: LoraSnapshot): string {
  const adapters = snap.adapters ?? [];
  if (adapters.length === 0) {
    return "No LoRA adapters are loaded on the active server.";
  }
  return adapters.map(formatLoraAdapter).join("\n");
}

function parseFiniteScale(rawScale?: string): number | undefined {
  if (rawScale === undefined) return undefined;
  const scale = Number(rawScale);
  return Number.isFinite(scale) ? scale : undefined;
}

function parseLoraScale(cmd: string, rawScale?: string): number | undefined {
  if (cmd === "off") return 0;
  if (cmd === "scale") return parseFiniteScale(rawScale);
  return parseFiniteScale(rawScale ?? "1");
}

function buildLoraSelectorEntry(selector: string, scale: number): Record<string, unknown> {
  return /^\d+$/.test(selector)
    ? { id: Number(selector), scale }
    : { name: selector, scale };
}

function buildLoraTargetPatch(cmd: string, selector?: string, rawScale?: string): unknown {
  if (!selector) return undefined;
  const scale = parseLoraScale(cmd, rawScale);
  if (scale === undefined) return undefined;
  return { adapters: [buildLoraSelectorEntry(selector, scale)], merge: true };
}

function buildLoraPatch(args: string[]): unknown {
  const cmd = (args[0] ?? "").toLowerCase();
  if (LORA_CLEAR_COMMANDS.has(cmd)) return { disable_all: true };
  if (!LORA_TARGET_COMMANDS.has(cmd)) return undefined;
  return buildLoraTargetPatch(cmd, args[1], args[2]);
}

async function loadInitialModels(connection: Connection): Promise<ProviderModelConfig[]> {
  if (!hasValidToken(connection.token)) {
    const reason =
      connection.enabled === false
        ? "The External control API is disabled."
        : "No API key found.";
    console.warn(
      `[AutoTuner] ${reason} Enable External control API in AutoTuner Settings, then /reload Pi.`,
    );
    return [];
  }
  try {
    return await fetchModels(connection.root, connection.token, new AbortController().signal);
  } catch (error) {
    console.warn(`[AutoTuner] Dynamic model discovery is not ready: ${errorMessage(error)}`);
    return [];
  }
}

function isAutoSelectReasonEligible(reason: string | undefined): boolean {
  if (reason === "new") return true;
  return reason === "startup" && !hasExplicitCliModelArg();
}

function hasExistingSessionMessages(ctx: ExtensionContext): boolean {
  const branch = ctx.sessionManager?.getBranch?.() ?? [];
  return branch.some((entry) => (entry as { type?: string })?.type === "message");
}

function isAutoSelectContextReady(ctx: ExtensionContext, token: string): boolean {
  if (!hasValidToken(token) || !ctx.hasUI) return false;
  return process.env.AUTOTUNER_AUTO_SELECT_ACTIVE?.trim() !== "0";
}

function isDifferentProviderSession(ctx: ExtensionContext): boolean {
  return ctx.model?.provider !== PROVIDER_ID && !hasExistingSessionMessages(ctx);
}

function shouldAutoSelectActiveModel(
  event: unknown,
  ctx: ExtensionContext,
  token: string,
): boolean {
  if (!isAutoSelectContextReady(ctx, token)) return false;
  const reason = (event as { reason?: string } | undefined)?.reason;
  return isAutoSelectReasonEligible(reason) && isDifferentProviderSession(ctx);
}

async function findOrRefreshProviderModel(
  ctx: ExtensionContext,
  modelId: string,
) {
  const existing = ctx.modelRegistry.find(PROVIDER_ID, modelId);
  if (existing) return existing;
  await ctx.modelRegistry.refresh?.({ providers: [PROVIDER_ID], allowNetwork: false });
  return ctx.modelRegistry.find(PROVIDER_ID, modelId);
}

function formatActiveModelNotice(
  status: AutoTunerStatus,
  model: { id: string; name?: string },
): string {
  const origin = status.managed_by === "manual" ? "manual " : "";
  const stateLabel = status.status === "loading" ? "loading" : "active";
  return `AutoTuner: using ${origin}${stateLabel} model (${model.name ?? model.id})`;
}

function resolveStatusModelId(status: AutoTunerStatus): string | undefined {
  return status.active_model ?? status.loading_model ?? undefined;
}

async function applyActiveModelFromStatus(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  status: AutoTunerStatus,
): Promise<void> {
  const activeId = resolveStatusModelId(status);
  if (!activeId) return;
  const model = await findOrRefreshProviderModel(ctx, activeId);
  if (model && (await pi.setModel(model))) {
    ctx.ui.notify(formatActiveModelNotice(status, model), "info");
  }
}

async function autoSelectActiveModel(
  pi: ExtensionAPI,
  connection: Connection,
  event: unknown,
  ctx: ExtensionContext,
): Promise<void> {
  if (!shouldAutoSelectActiveModel(event, ctx, connection.token)) return;
  try {
    const status = await fetchStatus(
      connection.root,
      connection.token,
      new AbortController().signal,
    );
    await applyActiveModelFromStatus(pi, ctx, status);
  } catch {
    // AutoTuner may still be starting or stopped; leave Pi's default intact.
  }
}

async function runLoraRequest(
  connection: Connection,
  patch: unknown,
): Promise<LoraSnapshot> {
  const url = `${connection.root}/api/v1/lora-adapters`;
  const signal = new AbortController().signal;
  if (patch === undefined) {
    return requestJson<LoraSnapshot>(url, connection.token, signal);
  }
  return requestJson<LoraSnapshot>(url, connection.token, signal, "POST", patch);
}

function parseLoraInvocation(args: string): { valid: boolean; patch?: unknown } {
  const parts = args.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return { valid: true };
  const patch = buildLoraPatch(parts);
  return { valid: patch !== undefined, patch };
}

async function executeLoraPatch(
  connection: Connection,
  patch: unknown,
  ctx: ExtensionContext,
): Promise<void> {
  try {
    const snap = await runLoraRequest(connection, patch);
    ctx.ui.notify(formatLoraList(snap), "info");
  } catch (error) {
    ctx.ui.notify(`LoRA request failed: ${errorMessage(error)}`, "error");
  }
}

async function handleLoraCommand(
  connection: Connection,
  args: string,
  ctx: ExtensionContext,
): Promise<void> {
  if (!hasValidToken(connection.token)) {
    ctx.ui.notify("AutoTuner Control API is not configured.", "warning");
    return;
  }
  const parsed = parseLoraInvocation(args);
  if (!parsed.valid) {
    ctx.ui.notify(
      "Usage: /lora [on <id|name> [scale] | off <id|name> | scale <id|name> <num> | clear]",
      "warning",
    );
    return;
  }
  await executeLoraPatch(connection, parsed.patch, ctx);
}

export default async function (pi: ExtensionAPI) {
  const connection = await resolveConnection();
  const models = await loadInitialModels(connection);

  pi.registerProvider(PROVIDER_ID, {
    name: "AutoTuner",
    baseUrl: `${connection.root}/v1`,
    apiKey: hasValidToken(connection.token)
      ? connection.token
      : "autotuner-not-configured",
    authHeader: true,
    api: "openai-completions",
    models,
    async refreshModels({ signal }) {
      if (!hasValidToken(connection.token)) return [];
      return fetchModels(connection.root, connection.token, signal);
    },
  });

  if (typeof pi.on === "function") {
    pi.on("session_start", (event, ctx) =>
      autoSelectActiveModel(pi, connection, event, ctx),
    );
  }

  if (typeof pi.registerCommand === "function") {
    pi.registerCommand("lora", {
      description: "Inspect or hot-swap AutoTuner LoRA adapters live",
      handler: (args, ctx) => handleLoraCommand(connection, args, ctx),
    });
  }
}
