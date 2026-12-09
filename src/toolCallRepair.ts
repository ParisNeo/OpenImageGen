
/**
 * @file        toolCallRepair.ts
 * @author      ParisNeo
 * @description Rewrite hallucinated native tool-calls into our tag-based XML.
 *
 * Reasoning-tuned chat models sometimes emit an OpenAI-style `tool_calls`
 * payload (or an Anthropic `tool_use` block, or a bare `{tool, params}` object)
 * referencing tools that our harness implements as XML tags such as
 * `<execute_code lang="python">…</execute_code>`. Untouched, such calls are
 * inert: the tag dispatcher never sees them and the model silently believes
 * the action ran. This module detects those payloads and rewrites them into
 * the equivalent tag so dispatch keeps working — without ever blocking or
 * scolding the model.
 *
 * XML tag literals are assembled from `LT`/`GT` constants so this source file
 * never contains a raw tag sequence that an external parser could mistake for
 * markup.
 */

const LT = "<";
const GT = ">";

type Args = Record<string, unknown>;
type Converter = (args: Args) => string | null;

const TAG_TOOLS: Record<string, Converter> = Object.create(null);

function register(names: string[], converter: Converter): void {
    for (const name of names) {
        TAG_TOOLS[name] = converter;
    }
}

function escapeAttr(value: unknown): string {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/"/g, "&quot;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

function strOr(args: Args, ...keys: string[]): string {
    for (const key of keys) {
        const candidate = args[key];
        if (typeof candidate === "string" && candidate.trim()) {
            return candidate;
        }
    }
    return "";
}

function normaliseArguments(raw: unknown): Args {
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
        return { ...(raw as Args) };
    }
    if (typeof raw === "string" && raw.trim()) {
        try {
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                return { ...(parsed as Args) };
            }
        } catch {
            return {};
        }
    }
    return {};
}

register(["execute_code", "run_python", "run_shell", "run_script"], (args) => {
    const code = strOr(args, "code", "script", "command", "cmd", "source");
    if (!code) {
        return null;
    }
    const lang = strOr(args, "lang", "language", "shell");
    let openTag = `${LT}execute_code`;
    if (lang) {
        openTag += ` lang="${escapeAttr(lang)}"`;
    }
    const closeTag = `${LT}/execute_code${GT}`;
    return `${openTag}${GT}\n${code}\n${closeTag}`;
});

register(["read_files", "read_file"], (args) => {
    let paths = args.paths ?? args.files ?? args.path;
    if (typeof paths === "string") {
        paths = [paths];
    }
    if (!Array.isArray(paths)) {
        return null;
    }
    const clean = paths
        .filter((p) => String(p).trim())
        .map((p) => String(p))
        .join("\n");
    if (!clean) {
        return null;
    }
    return `${LT}read_files${GT}\n${clean}\n${LT}/read_files${GT}`;
});

register(["write_files", "write_file"], (args) => {
    const path = strOr(args, "path", "file", "filename");
    let content = args.content;
    if (content === undefined || content === null) {
        content = args.text ?? args.body;
    }
    if (!path || content === undefined || content === null) {
        return null;
    }
    const openTag = `${LT}file path="${escapeAttr(path)}" action="write"${GT}`;
    const closeTag = `${LT}/file${GT}`;
    return `${openTag}\n${String(content)}\n${closeTag}`;
});

register(["list_personas"], () => `${LT}list_personas /${GT}`);

register(["spawn_subagent"], (args) => {
    const persona = strOr(args, "persona", "agent", "name");
    if (!persona) {
        return null;
    }
    const body = strOr(args, "task", "body", "prompt", "instruction");
    const attrs = [`persona="${escapeAttr(persona)}"`];
    const name = args.name;
    if (typeof name === "string" && name.trim() && name !== persona) {
        attrs.push(`name="${escapeAttr(name)}"`);
    }
    const maxRounds = args.max_rounds;
    if (typeof maxRounds === "number" && Number.isFinite(maxRounds)) {
        attrs.push(`max_rounds="${Math.trunc(maxRounds)}"`);
    }
    const openTag = `${LT}spawn_subagent ${attrs.join(" ")}${GT}`;
    const closeTag = `${LT}/spawn_subagent${GT}`;
    return `${openTag}\n${body}\n${closeTag}`;
});

interface ExtractedCall {
    name: string;
    args: Args;
}

function extractCall(call: Args): ExtractedCall | null {
    const fn = call.function;
    if (fn && typeof fn === "object" && !Array.isArray(fn)) {
        const fnObj = fn as Args;
        const name = fnObj.name;
        if (typeof name === "string" && name.trim()) {
            return { name: name.trim().toLowerCase(), args: normaliseArguments(fnObj.arguments) };
        }
        return null;
    }
    for (const key of ["name", "tool", "tool_name"]) {
        const value = call[key];
        if (typeof value === "string" && value.trim()) {
            const rawArgs = call.arguments ?? call.args ?? call.input;
            return { name: value.trim().toLowerCase(), args: normaliseArguments(rawArgs) };
        }
    }
    return null;
}

function iterCalls(payload: unknown): Args[] {
    if (Array.isArray(payload)) {
        return payload.flatMap((item) => iterCalls(item));
    }
    if (!payload || typeof payload !== "object") {
        return [];
    }
    const obj = payload as Args;
    const toolCalls = obj.tool_calls;
    if (Array.isArray(toolCalls)) {
        return toolCalls.filter((c): c is Args => Boolean(c) && typeof c === "object");
    }
    const content = obj.content;
    if (Array.isArray(content)) {
        const picked = content.filter(
            (item): item is Args =>
                Boolean(item) &&
                typeof item === "object" &&
                ((item as Args).type === "tool_use" || (item as Args).type === "tool_call"),
        );
        if (picked.length > 0) {
            return picked;
        }
    }
    if (obj.type === "tool_use" || obj.type === "tool_call") {
        return [obj];
    }
    const hasName = ["name", "tool", "tool_name"].some((k) => k in obj);
    const hasArgs = ["arguments", "args", "input"].some((k) => k in obj);
    return hasName && hasArgs ? [obj] : [];
}

function convertPayload(payload: unknown, registry: Record<string, Converter>): string | null {
    const calls = iterCalls(payload);
    if (calls.length === 0) {
        return null;
    }
    const tags: string[] = [];
    for (const call of calls) {
        const extracted = extractCall(call);
        if (!extracted) {
            return null;
        }
        const converter = registry[extracted.name];
        if (!converter) {
            return null;
        }
        const tag = converter(extracted.args);
        if (tag === null) {
            return null;
        }
        tags.push(tag);
    }
    return tags.join("\n");
}

function parseJson(blob: string): unknown {
    try {
        return JSON.parse(blob);
    } catch {
        return undefined;
    }
}

/**
 * Rewrite every hallucinated native tool-call found in `text` into XML tags.
 *
 * Only payloads whose tool names are known tag-based tools are rewritten;
 * unknown names, plain prose, and legitimate fenced code blocks are returned
 * unchanged so this transform is safe to run on every LLM reply. Custom
 * converters may be supplied to extend the default tag-tool registry.
 */
export function repairHallucinatedToolCalls(
    text: string,
    converters: Record<string, Converter> = {},
): string {
    if (!text || !text.trim()) {
        return text;
    }
    const registry: Record<string, Converter> = { ...TAG_TOOLS, ...converters };

    // Fenced code blocks with an optional language label (json / tool / tool_call).
    const fenceRe = /```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)```/g;
    let repaired = text.replace(fenceRe, (match, inner: string) => {
        const converted = convertPayload(parseJson(inner.trim()), registry);
        return converted !== null ? converted : match;
    });

    // Wrapped native calls: <tool_call>..</tool_call> or <function_call>..</function_call>.
    const xmlRe = /<(?:tool_call|function_call)>\s*([\s\S]*?)\s*<\/(?:tool_call|function_call)>/gi;
    repaired = repaired.replace(xmlRe, (match, inner: string) => {
        const converted = convertPayload(parseJson(inner.trim()), registry);
        return converted !== null ? converted : match;
    });

    const stripped = repaired.trim();
    if (stripped.startsWith("{") || stripped.startsWith("[")) {
        const converted = convertPayload(parseJson(stripped), registry);
        if (converted !== null) {
            return converted;
        }
    }

    return repaired;
}
