// Browser client for the voice Knowledge & Decision Agent.
// Protocol: docs/contracts.md, "Browser WebSocket protocol".
//
// Every string that comes from the server is written with textContent. Nothing
// from the network is ever parsed as HTML.

import { MicCapture, MicError, NoiseCheck, VoiceGate, pcmPeak } from "./audio-capture.js";
import { PcmPlayer, setAudioSession } from "./audio-player.js";
import { drawAudit, fetchAudit, plainName, planId } from "./audit.js";
import { DemoSocket } from "./demo.js";
import { clearDraft, draftBody, draftComplete, loadDraft, normaliseDraft, saveDraft } from "./fault-draft.js";
import { translate } from "./i18n.js";

const READY_TIMEOUT_MS = 15000;
// Drop mic audio rather than lag behind: 64 kB is two seconds of 16 kHz PCM.
const MAX_BUFFERED_BYTES = 64 * 1024;
const VOICE_PEAK = 0.06; // mic peak above this counts as the user speaking
const MAX_TRANSCRIPT_ITEMS = 200;
const MAX_ACTIONS = 50;
const LANGUAGES = ["auto", "en", "hi", "bn", "mr", "ta", "kn", "ml", "or", "kok", "bho"];
const LIMIT_WARNING_S = 30; // warn this long before the server's session limit
// Voice profiles the server knows. "" lets the server use its own default.
const PROFILES = ["", "quiet", "noisy", "ptt"];
// A new key: the choice saved under the old one was made when tapping was the default.
const PROFILE_KEY = "voice-agent.profile.v2";
// Hold-to-talk: keep sending a little after release so the last word is not cut,
// and treat a very short tap as a short hold.
const PTT_TAIL_MS = 300;
const PTT_MIN_HOLD_MS = 250;
// Waits before each try to reopen a dropped connection with the session's
// resumption handle. After the last one the session ends with an error.
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000];
// Tone that covers a knowledge lookup the agent started without speaking.
const HOLDING_TONE_EVERY_MS = 1500;
const HOLDING_TONE_MAX = 8;
// Network indicator: a round-trip probe this often; slower than this reads as weak.
const PING_EVERY_MS = 5000;
const WEAK_RTT_MS = 800;
// Microphone check: listen this long, and call the room noisy above this floor (dBFS).
const MIC_CHECK_MS = 2000;
const NOISY_FLOOR_DB = -40;

const $ = (id) => document.getElementById(id);
const dom = {
  body: document.body,
  conn: $("conn"),
  langMenu: $("lang-menu"),
  langCurrent: $("lang-current"),
  langs: $("langs"),
  health: $("health"),
  alert: $("alert"),
  alertText: $("alert-text"),
  alertClose: $("alert-close"),
  scroller: $("scroller"),
  transcript: $("transcript"),
  transcriptEmpty: $("transcript-empty"),
  tool: $("tool"),
  toolLabel: $("tool-label"),
  steps: $("steps"),
  sources: $("sources"),
  sourcesTitle: $("sources-title"),
  sourcesEmpty: $("sources-empty"),
  actions: $("actions"),
  actionsEmpty: $("actions-empty"),
  actionsCount: $("actions-count"),
  talk: $("talk"),
  talkLabel: $("talk-label"),
  end: $("end"),
  limit: $("limit"),
  limitText: $("limit-text"),
  limitCount: $("limit-count"),
  limitRestart: $("limit-restart"),
  hold: $("hold"),
  profile: $("profile"),
  status: $("status"),
  ask: $("ask"),
  askInput: $("ask-input"),
  examples: $("examples"),
  side: $("side"),
  sideOpen: $("side-open"),
  sideClose: $("side-close"),
  sideCount: $("side-count"),
  scrim: $("scrim"),
  theme: $("theme"),
  trace: $("trace"),
  speedFirst: $("speed-first"),
  speedAvg: $("speed-avg"),
  speedLookup: $("speed-lookup"),
  speedBarge: $("speed-barge"),
  net: $("net"),
  hint: $("hint"),
  hintText: $("hint-text"),
  hintClose: $("hint-close"),
  micCheck: $("mic-check"),
  micBarFill: $("mic-bar-fill"),
  micDb: $("mic-db"),
  demoBanner: $("demo-banner"),
  demoLeave: $("demo-leave"),
  demoStart: $("demo-start"),
  demoExample: $("demo-example"),
  auditPanel: $("audit-panel"),
  auditForm: $("audit-form"),
  auditId: $("audit-id"),
  audit: $("audit"),
  draftPanel: $("draft-panel"),
  draftForm: $("draft-form"),
  draftSaved: $("draft-saved"),
  draftFields: $("draft-fields"),
  draftStatus: $("draft-status"),
  draftSend: $("draft-send"),
  draftEdit: $("draft-edit"),
  draftDelete: $("draft-delete"),
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
const ICON_SHIELD = "M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6zM9 12l2.200 2.200L15.5 10";
const ICON_ALERT = "M12 4l9 16H3zM12 10v4M12 17.5v.01";
const ICON_CHECK = "M4 12.5l5 5L20 6.5";

function icon(d) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", d);
  svg.append(path);
  return svg;
}

const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;

const str = (v) => (typeof v === "string" ? v : v === undefined || v === null ? "" : String(v));

// --------------------------------------------------------------------------
// State
// --------------------------------------------------------------------------

/**
 * The live session, or null when idle.
 * @type {null | {
 *   ws: WebSocket, capture: MicCapture | null, player: PcmPlayer,
 *   ready: boolean, mic: "idle"|"pending"|"on"|"off", micIssue: string,
 *   stopping: boolean, pendingText: string[], readyTimer: number,
 *   sessionId: string, serverError: string, maxSeconds: number,
 *   endsAt: number, limitTimer: number, limitTick: number, limitReached: boolean
 * }}
 *
 * mic: "idle" = never asked for (text only), "pending" = asking, "on" = streaming,
 * "off" = asked for and not available (blocked, missing or stopped; see micIssue).
 */
let session = null;
let failed = false; // last session ended with an error; cleared on next start

// Text keys (see i18n.js) for each state of the talk button.
const UI = {
  idle: { status: "tapToTalk", conn: "notConnected", label: "start" },
  error: { status: "tryAgain", conn: "notConnected", label: "again" },
  connecting: { status: "connecting", conn: "connecting", label: "cancel" },
  listening: { status: "listening", conn: "live", label: "stop" },
  speaking: { status: "speaking", conn: "live", label: "stop" },
  micoff: { status: "micOff", conn: "liveMicOff", label: "stop" },
  text: { status: "textMode", conn: "liveText", label: "stop" },
  reconnecting: { status: "reconnecting", conn: "reconnecting", label: "stop" },
};

// The interface language follows the language menu; "auto" reads as English.
let uiLanguage = "auto";
const t = (key, vars) => translate(uiLanguage, key, vars);

/**
 * Words for a name the server sent (a step, a status, an audit event), looked up as
 * "<prefix>_<name>". A name with no entry is shown as it came, so a workflow or status
 * added on the server still reads sensibly here.
 */
function labelFor(prefix, name) {
  const key = `${prefix}_${name}`;
  const text = t(key);
  return text === key ? plainName(name) : text;
}

// Offline demo: scripted samples from demo.js instead of a server. While it is on the
// page says so in a banner that cannot be dismissed, in the header, in the title and on
// every sample, and nothing is fetched, verified or saved.
const demo = { on: false };
const offline = () => navigator.onLine === false;

function currentState() {
  const s = session;
  if (!s) return failed ? "error" : "idle";
  if (s.reconnecting) return "reconnecting";
  if (!s.ready) return "connecting";
  if (s.player.playing) return "speaking";
  if (s.mic === "on") return "listening";
  if (s.mic === "pending") return "connecting";
  return s.mic === "off" ? "micoff" : "text";
}

/** What the talk button does now: start a voice session, turn the mic on, or stop. */
function talkAction() {
  const s = session;
  if (!s) return "start";
  if (s.demo) return "stop"; // the demo never uses the microphone
  if (s.ready && (s.mic === "idle" || s.mic === "off")) return "mic";
  return "stop";
}

/** Status line for a hold-to-talk session, or "" when the usual one applies. */
function holdStatus(s, state) {
  if (!s || s.profile !== "ptt" || s.mic !== "on") return "";
  if (s.holding) return t("holdListening");
  if (state === "speaking") return t("holdSpeaking");
  return state === "listening" ? t("holdIdle") : "";
}

function render() {
  const state = currentState();
  const ui = UI[state];
  const s = session;
  const action = talkAction();
  const hold = holdMode();
  const holding = Boolean(s && s.holding);
  let status = holdStatus(s, state) || t(ui.status);
  // Hold-to-talk: before speaking (and after a typed question) the button is pressed and
  // held, not tapped.
  if (hold && (state === "idle" || state === "text")) status = t("holdStart");
  if (s && state === "speaking" && s.mic !== "on") status = t("speakingNoMic");
  if (s && state === "micoff" && s.micIssue) {
    status = `${s.micIssue} ${t("typeInstead")}`;
  }
  if (demo.on) status = s ? t(s.ready ? "demoLive" : "connecting") : t("demoIdle");
  else if (s && s.dropping) status = t("weakNet");
  dom.body.dataset.state = state;
  // Press-and-hold: the button is always a microphone; the End button ends the session.
  dom.body.dataset.talk = action === "stop" && !hold ? "stop" : "mic";
  dom.body.dataset.hold = hold ? "on" : "off";
  if (dom.status.textContent !== status) dom.status.textContent = status;
  // In the demo the header never says "Live".
  dom.conn.textContent = demo.on ? t("demoConn") : t(ui.conn);
  renderNet();
  if (action === "mic") dom.talkLabel.textContent = t("micOn");
  else dom.talkLabel.textContent = hold && action !== "start" ? t("holdButton") : t(ui.label);
  dom.talk.setAttribute("aria-pressed", (hold ? holding : action === "stop") ? "true" : "false");
  dom.talk.classList.toggle("is-held", hold && holding);
  // When the talk button does not stop the session (it turns the microphone on, or it
  // is press-and-hold), ending needs its own button.
  dom.end.hidden = !(action === "mic" || (hold && s));
  // Language and profile are sent in the start frame, so they are fixed per session.
  dom.langs.disabled = Boolean(s);
  dom.profile.disabled = Boolean(s);
  // The microphone button itself is held now; the separate hold button stays out of the way.
  dom.hold.hidden = true;
  if (state !== "listening") dom.talk.style.removeProperty("--level");
}

// -- network indicator -------------------------------------------------------

const NET_TEXT = { good: "netGood", weak: "netWeak", offline: "netOffline" };

/** "offline", "weak", "good", or "" when there is nothing to say (no live session). */
function netLevel() {
  if (offline()) return "offline";
  const s = session;
  if (!s || s.demo) return "";
  if (s.reconnecting) return "weak";
  if (!s.ready) return "";
  const backedUp = s.ws.bufferedAmount > MAX_BUFFERED_BYTES / 2;
  return s.dropping || backedUp || s.pingLate || s.rtt > WEAK_RTT_MS ? "weak" : "good";
}

function renderNet() {
  const level = netLevel();
  dom.net.hidden = !level;
  if (!level) return;
  dom.net.dataset.level = level;
  const text = t(NET_TEXT[level]);
  if (dom.net.textContent !== text) dom.net.textContent = text;
  const s = session;
  dom.net.title = s && s.rtt ? t("netRtt", { ms: Math.round(s.rtt) }) : "";
}

/** Send a round-trip probe; an unanswered one from last time means the link is slow. */
function probe(s) {
  if (session !== s || s.demo || !s.ready || s.ws.readyState !== WebSocket.OPEN) return;
  if (s.pingSentAt) s.pingLate = true;
  s.pingSentAt = performance.now();
  sendJson(s, { type: "ping", t: s.pingSentAt });
  renderNet();
}

// -- hint bar: advice that is not an error -----------------------------------

let hint = null; // { key, vars }

function renderHint() {
  dom.hint.hidden = !hint;
  dom.hintText.textContent = hint ? t(hint.key, hint.vars) : "";
}

function showHint(key, vars) {
  hint = { key, vars };
  renderHint();
}

function hideHint() {
  hint = null;
  renderHint();
}

function showError(message) {
  dom.alertText.textContent = message;
  dom.alert.hidden = false;
}

function clearError() {
  dom.alert.hidden = true;
  dom.alertText.textContent = "";
}

// --------------------------------------------------------------------------
// Language
// --------------------------------------------------------------------------

const PAGE_TITLE = document.title;

function selectedLanguage() {
  const checked = dom.langs.querySelector("input[name=lang]:checked");
  return checked && LANGUAGES.includes(checked.value) ? checked.value : "auto";
}

function restoreLanguage() {
  let saved = null;
  try {
    saved = localStorage.getItem("voice-agent.language");
  } catch (_) {
    /* storage blocked */
  }
  if (!LANGUAGES.includes(saved)) return;
  const input = dom.langs.querySelector(`input[name=lang][value="${saved}"]`);
  if (input) input.checked = true;
}

function syncLanguageLabel() {
  const checked = dom.langs.querySelector("input[name=lang]:checked");
  const label = checked && checked.nextElementSibling;
  dom.langCurrent.textContent = label ? label.textContent : t("profileAuto");
}

/** Put every piece of fixed page text into the chosen language. */
function applyLanguage() {
  uiLanguage = selectedLanguage();
  document.documentElement.lang = uiLanguage === "auto" ? "en" : uiLanguage;
  for (const node of document.querySelectorAll("[data-i18n]")) node.textContent = t(node.dataset.i18n);
  for (const node of document.querySelectorAll("[data-i18n-placeholder]")) {
    node.placeholder = t(node.dataset.i18nPlaceholder);
  }
  for (const node of document.querySelectorAll("[data-i18n-aria]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nAria));
  }
  // An example button sends the same words it shows.
  for (const node of document.querySelectorAll("[data-i18n-q]")) {
    node.textContent = node.dataset.q = t(node.dataset.i18nQ);
  }
  dom.langs.dataset.hint = t("langHint");
  document.title = demo.on ? `[${t("demoTag").toUpperCase()}] ${PAGE_TITLE}` : PAGE_TITLE;
  renderHint();
  renderDraft();
  render();
}

dom.langs.addEventListener("change", () => {
  syncLanguageLabel();
  applyLanguage();
  dom.langMenu.open = false;
  try {
    localStorage.setItem("voice-agent.language", selectedLanguage());
  } catch (_) {
    /* storage blocked */
  }
});

// --------------------------------------------------------------------------
// Voice profile (quiet room, noisy room, hold-to-talk)
// --------------------------------------------------------------------------

function selectedProfile() {
  return PROFILES.includes(dom.profile.value) ? dom.profile.value : "";
}

function restoreProfile() {
  let saved = null;
  try {
    saved = localStorage.getItem(PROFILE_KEY);
  } catch (_) {
    /* storage blocked */
  }
  // Press-and-hold is the default; the Room menu switches to a hands-free mode.
  dom.profile.value = PROFILES.includes(saved) ? saved : "ptt";
}

/**
 * True when the microphone button is press-and-hold: the hold-to-talk profile, outside
 * the scripted demo. In the other profiles a tap starts and stops the session.
 */
function holdMode() {
  const s = session;
  if (demo.on || (s && s.demo)) return false;
  return (s ? s.profile || s.wantedProfile : selectedProfile()) === "ptt";
}

dom.profile.addEventListener("change", () => {
  render(); // the idle line and the button follow the mode
  try {
    localStorage.setItem(PROFILE_KEY, selectedProfile());
  } catch (_) {
    /* storage blocked */
  }
});

// --------------------------------------------------------------------------
// Transcript
// --------------------------------------------------------------------------

const openBubble = { user: null, agent: null };

// What the current agent turn rests on, shown under its answer when it ends.
const turn = { agentItem: null, sources: [], gap: false, failed: false, firstAudioMs: 0, lookupMs: 0 };

// The sources each finished answer was verified against, so its chips keep working
// after a later answer has replaced the Evidence panel.
const answerSources = new WeakMap();

function nearBottom() {
  const s = dom.scroller;
  return s.scrollHeight - s.scrollTop - s.clientHeight < 80;
}

function appendTranscriptItem(item) {
  const stick = nearBottom();
  dom.transcriptEmpty.hidden = true;
  dom.transcript.append(item);
  while (dom.transcript.children.length > MAX_TRANSCRIPT_ITEMS) dom.transcript.firstElementChild.remove();
  if (stick) dom.scroller.scrollTop = dom.scroller.scrollHeight;
}

/**
 * Each transcript frame carries the next chunk of text (a delta) for its role.
 * Chunks are appended to that role's open bubble until the bubble is closed by
 * `final: true`, by a transcript from the other role, or by `turn_complete` /
 * `interrupted`. The next chunk then starts a new bubble.
 *
 * A typed question (`typed`) leaves an answer that is still arriving open: the rest of
 * that answer and its sources then stay in its own bubble, above the question, and do
 * not land under the question as a second reply.
 */
function onTranscript(role, text, final, typed = false) {
  if (role !== "user" && role !== "agent") return;
  if (!(typed && role === "user")) closeBubble(role === "user" ? "agent" : "user");
  let bubble = openBubble[role];
  if (!bubble) {
    if (!text) return;
    // A scripted demo reply is marked as one for good: the mark stays on it after
    // the demo is left.
    const scripted = role === "agent" && Boolean(session && session.demo);
    const item = el("li", `msg msg--${role} msg--interim${scripted ? " msg--demo" : ""}`);
    const who = scripted ? `Bolo · ${t("demoTag")}` : "Bolo";
    item.append(el("span", "who", role === "user" ? t("you") : who));
    const body = el("p", "text");
    body.dir = "auto";
    item.append(body);
    bubble = { item, body, text: "" };
    openBubble[role] = bubble;
    if (role === "agent") turn.agentItem = item;
    appendTranscriptItem(item);
  }
  const stick = nearBottom();
  if (text) {
    // The holding phrase and the answer share a bubble; keep their sentences apart.
    if (/[.!?।]$/.test(bubble.text) && /^\p{L}/u.test(text)) bubble.text += " ";
    bubble.text += text;
    bubble.body.textContent = bubble.text;
  }
  if (final) closeBubble(role);
  if (stick) dom.scroller.scrollTop = dom.scroller.scrollHeight;
}

function closeBubble(role, cut = false) {
  const bubble = openBubble[role];
  if (!bubble) return;
  bubble.item.classList.remove("msg--interim");
  if (cut) {
    bubble.item.classList.add("msg--cut");
    bubble.item.querySelector(".who").dataset.cut = t("interrupted");
  }
  openBubble[role] = null;
}

/**
 * Close the turn: mark the answer as verified (with its own sources) or as refused,
 * and show how long the first audio and the knowledge lookup took.
 */
function finishTurn() {
  const item = turn.agentItem;
  const stick = nearBottom();
  if (item && !item.querySelector(".msg-foot")) {
    const foot = el("div", "msg-foot");
    const scripted = item.classList.contains("msg--demo");
    if (scripted) {
      // Never "verified", never a source chip, never a timing: nothing was looked up.
      foot.append(icon(ICON_ALERT), el("span", "", t("demoFoot")));
    } else if (turn.failed) {
      // The lookup broke: nothing was checked, so this is not "not in approved knowledge".
      item.classList.add("msg--refused");
      foot.append(icon(ICON_ALERT), el("span", "", t("lookupFailed")));
    } else if (turn.gap) {
      item.classList.add("msg--refused");
      foot.append(icon(ICON_ALERT), el("span", "", t("refused")));
    } else if (turn.sources.length) {
      const sources = turn.sources;
      const n = sources.length;
      answerSources.set(item, sources);
      foot.append(
        icon(ICON_SHIELD),
        el("span", "", t("verified", { n })),
      );
      sources.forEach((source, i) => {
        const title = str(source.title) || str(source.entry_id) || t("untitled");
        const chip = el("button", "cite");
        chip.type = "button";
        chip.dataset.cite = String(i);
        chip.title = title;
        chip.setAttribute("aria-label", t("sourceN", { n: i + 1, title }));
        chip.append(
          el("span", "cite-num", i + 1),
          el("span", "cite-title", source.version ? `${title} · v${str(source.version)}` : title),
        );
        foot.append(chip);
      });
    }
    if (!scripted && (turn.firstAudioMs || turn.lookupMs)) {
      const times = el("span", "times");
      if (turn.firstAudioMs) {
        const badge = el("span", "badge badge--time", `${t("speedFirst")} ${seconds(turn.firstAudioMs)}`);
        badge.title = t("firstAudioTip");
        times.append(badge);
      }
      if (turn.lookupMs) {
        const badge = el("span", "badge badge--time", `${t("speedLookup")} ${seconds(turn.lookupMs)}`);
        badge.title = t("lookupTip");
        times.append(badge);
      }
      foot.append(times);
    }
    if (foot.childNodes.length) item.append(foot);
  }
  turn.agentItem = null;
  turn.sources = [];
  turn.gap = false;
  turn.failed = false;
  turn.firstAudioMs = 0;
  turn.lookupMs = 0;
  if (stick) dom.scroller.scrollTop = dom.scroller.scrollHeight;
}

function addNote(text, kind) {
  appendTranscriptItem(el("li", `note${kind ? ` note--${kind}` : ""}`, text));
}

// --------------------------------------------------------------------------
// Tool activity, sources, gap
// --------------------------------------------------------------------------

const LOOKUP_TOOL = "answer_from_knowledge";
const TOOL_LABELS = {
  answer_from_knowledge: "toolLookup",
  create_ticket: "toolTicket",
  log_device_fault: "toolFault",
  capture_tip: "toolTip",
  propose_plan: "toolPlan",
  execute_plan: "toolExecute",
  cancel_plan: "toolCancel",
  get_status: "toolStatus",
};

// The server reports only "started" and "done" for a lookup, so the three
// steps advance on a timer tuned to a typical lookup (about two seconds).
const STEP_DELAYS_MS = [700, 1700];
let stepTimers = [];
let lookupStartedAt = 0;

function setStep(active) {
  [...dom.steps.children].forEach((step, i) => {
    step.classList.toggle("is-done", i < active);
    step.classList.toggle("is-active", i === active);
  });
}

function clearStepTimers() {
  stepTimers.forEach((timer) => window.clearTimeout(timer));
  stepTimers = [];
}

function onTool(name, status) {
  const scripted = Boolean(session && session.demo);
  const known = TOOL_LABELS[name] ? t(TOOL_LABELS[name]) : t("working", { name });
  const label = scripted ? t("demoLookup") : known;
  const isLookup = name === LOOKUP_TOOL;
  clearStepTimers();
  dom.tool.classList.toggle("tool--failed", status === "failed");
  if (status === "started") {
    dom.toolLabel.textContent = isLookup ? label : `${label}…`;
    dom.steps.hidden = !isLookup;
    if (isLookup) {
      lookupStartedAt = performance.now();
      setStep(0);
      stepTimers = STEP_DELAYS_MS.map((delay, i) => window.setTimeout(() => setStep(i + 1), delay));
    }
    dom.tool.hidden = false;
  } else if (status === "failed") {
    dom.toolLabel.textContent = `${label}: ${t("failed")}`;
    dom.steps.hidden = true;
    dom.tool.hidden = false;
  } else {
    if (isLookup && lookupStartedAt) {
      if (!scripted) {
        turn.lookupMs = performance.now() - lookupStartedAt;
        dom.speedLookup.textContent = seconds(turn.lookupMs);
      }
      lookupStartedAt = 0;
      setStep(dom.steps.children.length); // all three done; shown briefly
      stepTimers = [window.setTimeout(hideTool, 600)];
    } else {
      dom.tool.hidden = true;
    }
    if (name === "capture_tip") addNote(t("tipSaved"));
  }
}

function hideTool() {
  clearStepTimers();
  dom.tool.hidden = true;
}

const SOURCE_KINDS = { document: "kindDocument", ticket: "kindTicket", wiki: "kindWiki", chat: "kindChat" };

// The Evidence panel follows the latest answer until the user opens an earlier
// answer's chip; the next `sources` or `gap` frame brings it back to the latest.
const panel = { latest: [], shown: null };

/** "2026-12-31" as "31 Dec 2026"; "" for anything that is not an ISO date. */
function formatDay(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(str(value));
  if (!match) return "";
  const day = new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])));
  try {
    return day.toLocaleDateString(dateLocale(), { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  } catch (_) {
    return match[0];
  }
}

/** When the entry applies: "valid from 1 Jan 2027" if it has not started, else "valid until ...". */
function validity(source) {
  const from = str(source.effective_from);
  const today = new Date().toISOString().slice(0, 10);
  if (formatDay(from) && from > today) return t("validFrom", { d: formatDay(from) });
  const until = formatDay(source.effective_to);
  return until ? t("validUntil", { d: until }) : "";
}

function fillSources(list, isLatest) {
  dom.sources.replaceChildren();
  panel.shown = list;
  dom.sourcesTitle.textContent = t(isLatest ? "sourcesTitle" : "sourcesEarlier");
  list.forEach((source, i) => {
    const item = el("li", "source");
    item.append(el("span", "source-num", i + 1));
    item.append(el("span", "source-title", str(source.title) || str(source.entry_id) || t("untitled")));
    const meta = el("span", "source-meta");
    const kindKey = SOURCE_KINDS[str(source.source_type)];
    const kind = kindKey ? t(kindKey) : "";
    const ref = str(source.source_ref);
    const parts = [kind && ref ? `${kind} ${ref}` : kind || ref, source.version ? `v${str(source.version)}` : "", validity(source)];
    // Only approved entries are indexed, so every source shown here is approved.
    meta.append(parts.filter(Boolean).join(" · "), parts.some(Boolean) ? " · " : "", el("span", "ok", t("approved")));
    item.append(meta);
    if (source.path) item.append(el("code", "source-path", str(source.path)));
    dom.sources.append(item);
  });
  dom.sourcesEmpty.hidden = list.length > 0;
  dom.sideCount.textContent = String(list.length);
  dom.sideCount.hidden = list.length === 0;
}

function renderSources(sources) {
  const list = Array.isArray(sources) ? sources.filter((s) => s && typeof s === "object") : [];
  panel.latest = list;
  turn.sources = list;
  fillSources(list, true);
}

function onLookupFailed() {
  // Nothing was checked, so the earlier sources no longer apply either.
  renderSources([]);
  turn.failed = true;
}

function onGap() {
  // The latest answer was "I don't know": the earlier sources no longer apply.
  renderSources([]);
  turn.gap = true;
}

/** Open the Evidence panel on one answer's own sources and highlight the chosen one. */
function showSource(sources, index) {
  if (panel.shown !== sources) fillSources(sources, sources === panel.latest);
  const item = dom.sources.children[index];
  if (!item) return;
  setSheet(true);
  item.scrollIntoView({ block: "nearest" });
  item.classList.remove("is-flash");
  void item.offsetWidth; // restart the highlight animation
  item.classList.add("is-flash");
}

// --------------------------------------------------------------------------
// Actions (tickets and device faults)
// --------------------------------------------------------------------------

const actionIds = new Set();

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  try {
    return date.toLocaleString(dateLocale(), { dateStyle: "medium", timeStyle: "short" });
  } catch (_) {
    return date.toLocaleString();
  }
}

const STEP_LABELS = {
  log_fault: "stepLogFault",
  check_entitlement: "stepEntitlement",
  create_ticket: "stepTicket",
  reserve_part: "stepPart",
  book_visit: "stepVisit",
  notify_clinic: "stepNotify",
};
const STEP_STATUS = { done: "stDone", failed: "stNotDone", skipped: "stSkipped", compensated: "stUndone" };
const stepStatus = (status) => (status === "started" ? "…" : STEP_STATUS[status] ? t(STEP_STATUS[status]) : labelFor("status", str(status)));
// Record and plan statuses the server sends as plain words.
const RECORD_STATUS = { open: "stOpen", logged: "stLogged", done: "stDone", partial: "stPartial", failed: "stFailed", closed: "stClosed", cancelled: "stCancelled" };
const recordStatus = (status) => (RECORD_STATUS[status] ? t(RECORD_STATUS[status]) : labelFor("status", str(status)));
const PRIORITY = { low: "prLow", medium: "prMedium", high: "prHigh" };

const MIC_ERRORS = { denied: "micDenied", unavailable: "micUnavailable", insecure: "micInsecure", unsupported: "micUnsupported", failed: "micFail" };
/** The microphone error in the page language (the English text is the fallback). */
function micMessage(err) {
  return MIC_ERRORS[err.kind] ? t(MIC_ERRORS[err.kind]) : err.message;
}

/** The locale for dates: the chosen language as Indian usage ("hi-IN"), or the browser's. */
function dateLocale() {
  if (uiLanguage === "auto") return undefined;
  // Browsers lack Bhojpuri dates and print Konkani ones as "2027 M03 31": use Hindi or Marathi.
  const tries = { en: ["en-IN"], bho: ["bho-IN", "hi-IN"], kok: ["mr-IN"] }[uiLanguage] || [`${uiLanguage}-IN`];
  try {
    return tries.find((code) => Intl.DateTimeFormat.supportedLocalesOf(code).length);
  } catch (_) {
    return undefined;
  }
}

function rupees(amount) {
  return `Rs ${Number(amount).toLocaleString("en-IN")}`;
}

/** One line per step. `steps` come from a proposed plan (summary, chargeable) or from a
 *  plan that ran (step, status, ref, detail). */
function stepList(steps) {
  const list = el("ol", "plan-steps");
  for (const step of Array.isArray(steps) ? steps : []) {
    if (!step || typeof step !== "object") continue;
    const name = str(step.name || step.step);
    const line = el("li", `plan-step plan-step--${str(step.status) || "planned"}`);
    line.dataset.step = name;
    line.append(el("span", "plan-step-name", str(step.summary) || (STEP_LABELS[name] ? t(STEP_LABELS[name]) : labelFor("step", name))));
    if (step.chargeable) line.append(el("span", "badge badge--high", t("chargeable")));
    if (step.ref) line.append(el("span", "action-id", str(step.ref)));
    if (step.status) line.append(el("span", "badge", stepStatus(step.status)));
    if (step.status && step.detail) line.append(el("span", "plan-step-detail", str(step.detail)));
    list.append(line);
  }
  return list;
}

/** A multi-step plan: either the proposal waiting for a yes, or the outcome after it ran. */
function planNode(plan) {
  const ran = Array.isArray(plan.results);
  const item = el("li", "action action--plan");
  const head = el("div", "action-head");
  head.append(el("span", "badge badge--kind", t("planOutcome")));
  if (plan.id) head.append(el("span", "action-id", str(plan.id)));
  if (ran && plan.status) {
    head.append(el("span", `badge badge--${plan.status === "done" ? "plain" : "high"}`, recordStatus(plan.status)));
  }
  item.append(head);
  if (plan.title) item.append(el("p", "action-title", str(plan.title)));
  for (const field of Array.isArray(plan.fields) ? plan.fields : []) {
    // A serial is shown in the same short groups the agent reads it back in, so the
    // user can check it digit by digit.
    const value = field.say_as ? `${str(field.value)}  (${str(field.say_as)})` : str(field.value);
    item.append(el("p", "action-meta", `${str(field.label)}: ${value}`));
  }
  // An order's lines, each with the price the knowledge base gives.
  for (const row of !ran && Array.isArray(plan.lines) ? plan.lines : []) {
    const price = Number.isFinite(row.line_inr) ? ` · ${rupees(row.line_inr)}` : "";
    const stock = row.stock ? ` · ${str(row.stock)}` : "";
    item.append(el("p", "action-meta", `${str(row.qty)} × ${str(row.name) || str(row.part)} (${str(row.part)})${price}${stock}`));
  }
  item.append(stepList(ran ? plan.results : plan.steps));
  // Sign-off: shown before the yes, and again while the plan waits for the approver.
  if (plan.approval && (plan.approval.required || plan.status === "pending_approval")) {
    const role = labelFor("role", str(plan.approval.approver_role) || "supervisor");
    const line = el("p", "action-title plan-approval", t(ran ? "approvalWaiting" : "approvalNeeded", { role }));
    item.append(line);
    if (plan.approval.reason) item.append(el("p", "action-meta", str(plan.approval.reason)));
  }
  if (!ran) {
    let cost = plan.chargeable_inr > 0 ? t("chargeableRs", { amount: rupees(plan.chargeable_inr) }) : t("noCharge");
    if (Array.isArray(plan.total_excludes) && plan.total_excludes.length) {
      cost = t("totalExcludes", { cost, list: plan.total_excludes.map(str).join(", ") });
    }
    // A refund's amount is not on record: the card says "to be quoted" in its fields, never a figure.
    if (!plan.amount_to_be_quoted) {
      item.append(el("p", "action-title", plan.labour_quote_needed ? t("plusLabour", { cost }) : cost));
    }
    for (const reason of Array.isArray(plan.reasons) ? plan.reasons : []) {
      item.append(el("p", "action-meta", str(reason)));
    }
    const sources = (Array.isArray(plan.sources) ? plan.sources : [])
      .map((source) => `${str(source.title)} v${str(source.version)}`)
      .join(" · ");
    if (sources) item.append(el("p", "action-meta", t("basedOn", { list: sources })));
  }
  if (ran && plan.say) item.append(el("p", "action-desc", str(plan.say)));
  const when = formatTime(plan.created_at);
  if (when) item.append(el("p", "action-meta", when));
  const id = planId(plan.id || plan.plan_id);
  if (id) item.append(auditButton(id));
  return item;
}

/** The request cannot be done as asked: say why, with the entries the reasons come from. */
function onPlanRefused(msg) {
  const item = el("li", "action action--plan logged");
  const head = el("div", "logged-head");
  head.append(icon(ICON_ALERT), t("planRefused"));
  item.append(head);
  for (const reason of Array.isArray(msg.reasons) ? msg.reasons : []) {
    item.append(el("p", "action-meta", str(reason)));
  }
  const sources = (Array.isArray(msg.sources) ? msg.sources : [])
    .map((source) => `${str(source.title)} v${str(source.version)}`)
    .join(" · ");
  if (sources) item.append(el("p", "action-meta", t("basedOn", { list: sources })));
  item.append(el("p", "action-meta", t("nothingSaved")));
  appendTranscriptItem(item);
}

/** Opens the plan's read-only audit trail under Evidence. It runs nothing. */
function auditButton(id) {
  const button = el("button", "audit-open", t("auditOpen"));
  button.type = "button";
  button.dataset.audit = id;
  return button;
}

let auditSeq = 0; // only the latest lookup may draw

async function showAudit(id) {
  if (demo.on) return; // the demo shows no real records
  dom.auditId.value = id;
  dom.audit.replaceChildren(el("p", "empty", t("auditLoading")));
  setSheet(true);
  dom.auditPanel.scrollIntoView({ block: "nearest" });
  const seq = ++auditSeq;
  try {
    const data = await fetchAudit(id);
    if (seq !== auditSeq) return;
    drawAudit(dom.audit, id, data, { el, t, label: labelFor, formatTime });
  } catch (_) {
    if (seq === auditSeq) dom.audit.replaceChildren(el("p", "empty", t("auditFail")));
  }
}

function actionNode(kind, record) {
  if (kind === "plan") return planNode(record);
  const isFault = kind === "fault";
  const item = el("li", `action action--${isFault ? "fault" : "ticket"}`);

  const head = el("div", "action-head");
  head.append(el("span", "badge badge--kind", isFault ? t("fault") : t("kindTicket")));
  if (record.id) head.append(el("span", "action-id", str(record.id)));
  if (record.status) head.append(el("span", "badge", recordStatus(record.status)));
  if (!isFault && record.priority) {
    const priority = PRIORITY[record.priority] ? t(PRIORITY[record.priority]) : `${str(record.priority)} priority`;
    head.append(el("span", `badge badge--${record.priority === "high" ? "high" : "plain"}`, priority));
  }
  item.append(head);

  const title = isFault
    ? [str(record.device_id), str(record.fault_code)].filter(Boolean).join(" · ")
    : str(record.summary);
  // The grouped form the agent reads back ("P12, 48, 39, 01"), to check digit by digit.
  const spoken = isFault && record.say_as ? str(record.say_as.device_id) : "";
  if (title) item.append(el("p", "action-title", title));
  if (spoken) item.append(el("p", "action-meta", t("readBackAs", { v: spoken })));
  if (record.description) item.append(el("p", "action-desc", str(record.description)));

  const meta = [];
  if (!isFault && record.customer) meta.push(t("customer", { v: str(record.customer) }));
  if (isFault && record.location) meta.push(t("location", { v: str(record.location) }));
  const when = formatTime(record.created_at);
  if (when) meta.push(when);
  if (meta.length) item.append(el("p", "action-meta", meta.join(" · ")));
  return item;
}

// A write the agent wants to make. The server saves nothing until the user says yes or
// presses Confirm here; the buttons help when the room is too noisy for a spoken yes.
let confirmCard = null; // { id, item, buttons }
const CONFIRM_TITLES = { fault: "confirmFault", ticket: "confirmTicket", plan: "confirmPlan" };
const CONFIRM_KINDS = { fault: "fault", ticket: "ticket" }; // anything else is a workflow plan
const CONFIRM_OUTCOMES = {
  declined: "outCancelled",
  expired: "outExpired",
  replaced: "outReplaced",
  demo: "demoNothingSaved", // only the offline demo answers with this
};

function showConfirm(s, msg) {
  const id = str(msg.id);
  if (!id || !msg.details || typeof msg.details !== "object") return;
  if (confirmCard) closeConfirm(confirmCard.id, "replaced");
  const kind = CONFIRM_KINDS[msg.kind] || "plan";
  const details = msg.say_as ? { ...msg.details, say_as: msg.say_as } : msg.details;
  const item = actionNode(kind, details);
  item.classList.add("logged", "confirm-card");
  const scripted = Boolean(s.demo);
  if (scripted) item.classList.add("confirm-card--demo");
  item.prepend(el("div", "logged-head", t(scripted ? "demoConfirmTitle" : CONFIRM_TITLES[kind])));
  const buttons = el("div", "confirm-buttons");
  const yes = el("button", "confirm-yes", t("confirm"));
  const no = el("button", "confirm-no", t("cancel"));
  yes.type = no.type = "button";
  const press = (accept) => {
    yes.disabled = no.disabled = true;
    if (session === s) sendJson(s, { type: "confirm", id, accept });
  };
  yes.addEventListener("click", () => press(true));
  no.addEventListener("click", () => press(false));
  buttons.append(yes, no);
  item.append(buttons, el("p", "action-meta", t(scripted ? "demoConfirmHint" : "confirmHint")));
  confirmCard = { id, item, buttons };
  appendTranscriptItem(item);
}

function closeConfirm(id, outcome) {
  if (!confirmCard || confirmCard.id !== id) return;
  const { item, buttons } = confirmCard;
  confirmCard = null;
  // A confirmed write shows up as its own "Confirmed and raised" card, so drop this one.
  // A confirmed plan stays, without its buttons, to show each step as it runs.
  if (outcome === "confirmed" && item.classList.contains("action--plan")) {
    buttons.remove();
    item.lastElementChild.textContent = t("confirmedWorking");
    planProgress = item;
  } else if (outcome === "confirmed") item.remove();
  else {
    buttons.remove();
    item.classList.add("confirm-card--closed");
    item.lastElementChild.textContent = t(CONFIRM_OUTCOMES[outcome] || "outClosed");
  }
}

// The card of the plan that is running now; `plan_step` frames tick off its steps.
let planProgress = null;

function onPlanStep(msg) {
  const line = planProgress && planProgress.querySelector(`[data-step="${CSS.escape(str(msg.step))}"]`);
  // The first step frame names the plan, so its audit trail can be opened from the card.
  const id = planId(msg.plan_id);
  if (planProgress && id && !planProgress.querySelector("[data-audit]")) {
    planProgress.lastElementChild.before(auditButton(id));
  }
  if (!line) return;
  line.className = `plan-step plan-step--${str(msg.status)}`;
  line.querySelectorAll(".badge:not(.badge--high), .action-id, .plan-step-detail").forEach((node) => node.remove());
  if (msg.ref) line.append(el("span", "action-id", str(msg.ref)));
  line.append(el("span", "badge", stepStatus(msg.status)));
}

/** @returns {boolean} true if the record was new */
function addAction(kind, record, { prepend }) {
  if (!record || typeof record !== "object") return false;
  const key = `${kind}:${str(record.id)}`;
  if (record.id && actionIds.has(key)) return false;
  actionIds.add(key);
  const node = actionNode(kind, record);
  if (prepend) dom.actions.prepend(node);
  else dom.actions.append(node);
  while (dom.actions.children.length > MAX_ACTIONS) dom.actions.lastElementChild.remove();
  dom.actionsEmpty.hidden = true;
  dom.actionsCount.textContent = String(dom.actions.children.length);
  return true;
}

// --------------------------------------------------------------------------
// Live trace: voice activity drawn like an ECG strip above the talk button
// --------------------------------------------------------------------------

// One heartbeat-shaped pulse, scaled by how loud the current speaker is.
const PULSE = [0, 0.1, 0.18, 0.08, 0, -0.22, 1, -0.5, 0, 0, 0.08, 0.2, 0.1, 0, 0, 0, 0, 0];
const TRACE_POINTS = 180;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

const trace = {
  micLevel: 0,
  analyser: null,
  samples: null,
  points: new Float32Array(TRACE_POINTS),
  phase: 0,
  frame: 0,
  colors: { user: "#000", agent: "#000", idle: "#888" },

  readColors() {
    const css = getComputedStyle(document.documentElement);
    this.colors = {
      user: css.getPropertyValue("--trace-user").trim(),
      agent: css.getPropertyValue("--trace-agent").trim(),
      idle: css.getPropertyValue("--border").trim(),
    };
  },

  /** Tap the agent's playback so the trace follows what is actually heard. */
  attach(player) {
    this.analyser = null;
    try {
      const analyser = player.ctx.createAnalyser();
      analyser.fftSize = 256;
      player.gain.connect(analyser);
      this.analyser = analyser;
      this.samples = new Uint8Array(analyser.fftSize);
    } catch (_) {
      /* the trace is decoration; playback works without it */
    }
  },

  level(state) {
    if (state === "listening") {
      this.micLevel *= 0.9; // decay between mic chunks
      return this.micLevel;
    }
    if (state === "speaking" && this.analyser) {
      this.analyser.getByteTimeDomainData(this.samples);
      let peak = 0;
      for (const v of this.samples) peak = Math.max(peak, Math.abs(v - 128));
      return Math.min(1, (peak / 128) * 2.2);
    }
    return 0;
  },

  run() {
    if (this.frame || reducedMotion.matches) return this.draw("idle");
    const tick = () => {
      const state = dom.body.dataset.state;
      const level = this.level(state);
      if (level > 0.05 || this.phase > 0) this.phase = (this.phase + 1) % PULSE.length;
      this.points.copyWithin(0, 1);
      this.points[TRACE_POINTS - 1] = PULSE[this.phase] * Math.min(1, 0.25 + level);
      this.draw(state);
      const flat = !session && this.points.every((v) => v === 0);
      this.frame = flat ? 0 : requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  },

  draw(state) {
    const canvas = dom.trace;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 1.75 * ratio;
    ctx.lineJoin = "round";
    ctx.strokeStyle =
      state === "speaking" ? this.colors.agent : state === "listening" ? this.colors.user : this.colors.idle;
    ctx.beginPath();
    const mid = height / 2;
    const reach = height / 2 - 2 * ratio;
    for (let i = 0; i < TRACE_POINTS; i++) {
      const x = (i / (TRACE_POINTS - 1)) * width;
      const y = mid - this.points[i] * reach;
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.stroke();
  },
};

// --------------------------------------------------------------------------
// Session
// --------------------------------------------------------------------------

function socketUrl() {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}/ws/live`;
}

function sendJson(s, payload) {
  if (s.ws.readyState === WebSocket.OPEN) s.ws.send(JSON.stringify(payload));
}

/**
 * Open a session. With `withMic` false nothing asks for the microphone: the user
 * types, the agent still speaks, and the talk button can turn the microphone on later.
 * Call synchronously inside a tap or a submit.
 */
function start(withMic) {
  if (session) return;
  failed = false;
  clearError();
  hideLimit();
  hideHint();
  dom.speedBarge.textContent = "0";
  if (!demo.on && offline()) {
    // Fail fast instead of waiting for a socket that cannot open. The fault draft
    // (under Evidence) works without a connection.
    failed = true;
    showError(t("offlineStart"));
    renderDraft();
    render();
    return;
  }

  // Audio contexts are created here, synchronously inside the tap, so mobile
  // browsers allow them to run.
  const player = new PcmPlayer({ onPlayingChange: render });
  let ws;
  try {
    player.init();
    trace.attach(player);
    ws = demo.on ? new DemoSocket(demoScript()) : new WebSocket(socketUrl());
  } catch (err) {
    player.close();
    failed = true;
    showError(t("connectFail"));
    render();
    return;
  }

  const s = {
    ws,
    capture: null,
    player,
    ready: false,
    mic: "idle",
    micIssue: "",
    stopping: false,
    pendingText: [],
    readyTimer: 0,
    sessionId: "",
    serverError: "",
    // Session time limit, from the `ready` frame.
    maxSeconds: 0,
    endsAt: 0,
    limitTimer: 0,
    limitTick: 0,
    limitReached: false,
    // Response latency: end of the user's speech (or a typed send) to first agent audio.
    lastVoiceAt: 0,
    agentTurnOpen: false,
    latencies: [],
    // What the start frame asks for. Kept so a reconnect asks for the same.
    language: selectedLanguage(),
    wantedProfile: selectedProfile(),
    // What the server answered in `ready`.
    profile: "",
    gate: null, // VoiceGate when the server turned the client voice gate on
    // Hold-to-talk button state.
    holding: false,
    holdAt: 0,
    holdTimer: 0,
    // Reconnecting, here or between the server and the model.
    reconnecting: false,
    resumeHandle: "",
    retries: 0,
    retryTimer: 0,
    toneTimer: 0,
    // True for a scripted demo session: no server, no microphone, nothing saved.
    demo: demo.on,
    // Network indicator.
    pingTimer: 0,
    pingSentAt: 0,
    pingLate: false,
    rtt: 0,
    dropping: false, // microphone audio is being dropped because the uplink is backed up
    // Microphone check for the first seconds of capture, then the room's noise floor.
    micCheck: null,
    micCheckDrawn: 0,
    noiseDb: null,
    falseBargeIns: 0,
  };
  session = s;
  wireSocket(s, ws);
  trace.run();
  if (!s.demo) s.pingTimer = window.setInterval(() => probe(s), PING_EVERY_MS);

  if (withMic && !s.demo) startMic(s);

  render();
}

/**
 * Make `ws` the session's socket and listen to it. Used for the first
 * connection and for each reconnect; events from an older socket are ignored.
 */
function wireSocket(s, ws) {
  ws.binaryType = "arraybuffer";
  s.ws = ws;
  const current = () => session === s && s.ws === ws;

  window.clearTimeout(s.readyTimer);
  s.readyTimer = window.setTimeout(() => {
    if (current() && !s.ready) fail(s, t("noResponse"));
  }, READY_TIMEOUT_MS);

  ws.addEventListener("open", () => {
    if (!current()) return;
    const frame = { type: "start", language: s.language };
    if (s.wantedProfile) frame.profile = s.wantedProfile;
    if (s.resumeHandle) frame.resume = s.resumeHandle;
    sendJson(s, frame);
  });
  ws.addEventListener("message", (event) => {
    if (!current()) return;
    if (typeof event.data === "string") onServerText(s, event.data);
    else if (event.data instanceof ArrayBuffer) {
      // While the hold-to-talk button is down the user is speaking: whatever the
      // agent was still saying is not played.
      if (s.holding) return;
      onAgentAudioStart(s);
      s.player.enqueue(event.data);
    }
  });
  ws.addEventListener("close", () => {
    if (!current() || s.stopping) return;
    if (s.limitReached) {
      endAtLimit(s);
      return;
    }
    if (canReconnect(s)) {
      reconnect(s);
      return;
    }
    fail(
      s,
      s.serverError
        ? `${s.serverError} ${t("ended")}`
        : s.ready || s.reconnecting
        ? t("closed")
        : t("unreachable"),
    );
  });
  // A failed socket always fires "close" too; that handler reports it.
}

// A dropped connection is reopened only when the server gave this session a
// resumption handle, did not end it on purpose (it says why in an `error`
// frame first), and there are tries left.
function canReconnect(s) {
  return Boolean(s.resumeHandle) && !s.serverError && s.retries < RECONNECT_DELAYS_MS.length;
}

/** Reopen the connection after a wait and resume the conversation from the handle. */
function reconnect(s) {
  const delay = RECONNECT_DELAYS_MS[s.retries];
  s.retries += 1;
  s.ready = false;
  s.reconnecting = true;
  releaseHold(s);
  stopHoldingTone(s);
  s.player.flush();
  s.agentTurnOpen = false;
  closeBubble("user");
  closeBubble("agent");
  hideTool();
  // The server's side of a pending confirmation went with the old connection,
  // so the card must not look as if it could still be confirmed.
  if (confirmCard) closeConfirm(confirmCard.id, "expired");
  render();
  window.clearTimeout(s.readyTimer);
  s.retryTimer = window.setTimeout(() => {
    if (session !== s) return;
    let ws;
    try {
      ws = new WebSocket(socketUrl());
    } catch (_) {
      fail(s, t("closed"));
      return;
    }
    wireSocket(s, ws);
  }, delay);
}

/**
 * Ask for the microphone and start streaming it into the session. Call synchronously
 * inside a tap. A blocked or missing microphone is not an error: the session carries
 * on as text, and the status line says why.
 */
function startMic(s) {
  if (s.demo) return;
  if (s.capture) s.capture.stop();
  s.mic = "pending";
  s.micIssue = "";
  s.micCheck = new NoiseCheck({ ms: MIC_CHECK_MS });
  const capture = new MicCapture({
    onChunk: (pcm) => {
      if (s.capture !== capture) return;
      checkMic(s, pcm);
      onMicChunk(s, pcm);
    },
    onEnded: () => {
      if (session !== s || s.capture !== capture) return;
      s.mic = "off";
      s.micIssue = t("micStoppedShort");
      render();
    },
  });
  s.capture = capture;

  let micStart;
  // iOS only opens the microphone in this mode; it still plays on the loudspeaker.
  setAudioSession("play-and-record");
  try {
    capture.prepare();
    micStart = capture.start();
  } catch (err) {
    micStart = Promise.reject(err);
  }
  micStart.then(
    () => {
      if (session !== s || s.capture !== capture) return;
      s.mic = "on";
      // Output names are known now that the microphone is allowed: keep a phone on its
      // loudspeaker, not the earpiece.
      s.player.preferLoudspeaker();
      resumePress();
      render();
    },
    (err) => {
      if (session !== s || s.capture !== capture) return;
      s.mic = "off";
      capture.stop();
      setAudioSession("playback"); // typed questions are still answered aloud
      s.micIssue = err instanceof MicError ? micMessage(err) : t("micFail");
      render();
    },
  );
  render();
}

/**
 * Microphone check: a level meter for the first two seconds of capture, then advice if
 * the room is loud. It runs alongside the session and holds nothing back, so a user who
 * speaks at once is still heard.
 */
function checkMic(s, pcm) {
  const check = s.micCheck;
  if (!check || session !== s) return;
  const done = check.push(pcm);
  const now = performance.now();
  if (now - s.micCheckDrawn > 100) {
    s.micCheckDrawn = now;
    // -70 dBFS (a silent room) to -10 dBFS (loud) across the bar.
    const fill = Math.max(0, Math.min(1, (check.lastDb + 70) / 60));
    dom.micBarFill.style.width = `${Math.round(fill * 100)}%`;
    dom.micDb.textContent = `${Math.round(check.lastDb)} dB`;
    dom.micCheck.hidden = false;
  }
  if (!done) return;
  s.micCheck = null;
  s.noiseDb = check.floorDb();
  dom.micCheck.hidden = true;
  const holdToTalk = (s.profile || s.wantedProfile) === "ptt";
  if (s.noiseDb > NOISY_FLOOR_DB && !holdToTalk) showHint("micNoisy", { db: Math.round(s.noiseDb) });
}

// How long after the agent's voice stops the microphone stays shut when there is no echo
// cancellation: the room is still ringing with it.
const ECHO_TAIL_MS = 400;

function onMicChunk(s, pcm) {
  if (session !== s || !s.ready || s.ws.readyState !== WebSocket.OPEN) return;
  if (s.ws.bufferedAmount > MAX_BUFFERED_BYTES) {
    // The uplink is more than two seconds behind: drop audio rather than lag. Say so
    // once, and tell the server the audio paused so the model does not wait for more.
    if (!s.dropping) {
      s.dropping = true;
      if (s.profile !== "ptt") sendJson(s, { type: "audio_end" });
      render();
    }
    return;
  }
  if (s.dropping) {
    s.dropping = false;
    render();
  }
  // Hold-to-talk: nothing is heard, shown or sent unless the button is down.
  if (s.profile === "ptt" && !s.holding) return;
  // No echo cancellation (Android, see audio-capture.js): the microphone hears the agent
  // on the loudspeaker, so nothing is sent while it speaks or just after. To cut in,
  // the user types, or uses Hold to talk (the default room setting).
  if (s.capture && s.capture.openSpeaker && s.profile !== "ptt") {
    const now = performance.now();
    if (s.player.playing) s.echoUntil = now + ECHO_TAIL_MS;
    if (now < (s.echoUntil || 0)) return;
  }
  const peak = pcmPeak(pcm);
  trace.micLevel = Math.min(1, peak * 2.5);
  dom.talk.style.setProperty("--level", trace.micLevel.toFixed(2));
  // Ignore the mic while the agent talks, so its echo is not mistaken for the user.
  if (peak > VOICE_PEAK && !s.agentTurnOpen) s.lastVoiceAt = performance.now();
  if (!s.gate) {
    s.ws.send(pcm);
    return;
  }
  // Voice gate: send speech (with a little before and after it), not silence.
  const out = s.gate.push(pcm, peak, s.player.playing);
  for (const chunk of out.send) s.ws.send(chunk);
  if (out.ended) sendJson(s, { type: "audio_end" });
}

// -- hold-to-talk ----------------------------------------------------------

// True while the microphone button is down (pointer or key), whatever the session's state.
let talkPressed = false;

function holdDown() {
  const s = session;
  if (!s || !s.ready || s.reconnecting || s.profile !== "ptt" || s.mic !== "on") return;
  // Pressed again before the tail of the last press ran out: same utterance.
  window.clearTimeout(s.holdTimer);
  s.holdTimer = 0;
  if (s.holding) return;
  s.holding = true;
  s.holdAt = performance.now();
  // Pressing is barge-in: silence the agent here at once. The server interrupts
  // the model when it sees the activity start.
  s.player.flush();
  stopHoldingTone(s);
  sendJson(s, { type: "activity_start" });
  render();
}

function holdUp() {
  const s = session;
  if (!s || !s.holding || s.holdTimer) return;
  const held = performance.now() - s.holdAt;
  s.holdTimer = window.setTimeout(() => {
    s.holdTimer = 0;
    if (session !== s || !s.holding) return;
    s.holding = false;
    s.lastVoiceAt = performance.now();
    sendJson(s, { type: "activity_end" });
    render();
  }, Math.max(PTT_TAIL_MS, PTT_MIN_HOLD_MS - held));
}

/** The button was pressed before the session could listen: start listening now. */
function resumePress() {
  if (talkPressed && holdMode()) holdDown();
}

/** Forget a press without telling the server (the connection it was made on is gone). */
function releaseHold(s) {
  window.clearTimeout(s.holdTimer);
  s.holdTimer = 0;
  s.holding = false;
}

// -- holding tone ----------------------------------------------------------

/** One soft, short tone on the agent's audio output. */
function playTone(player) {
  const ctx = player.ctx;
  if (!ctx || ctx.state === "closed") return;
  try {
    const now = ctx.currentTime;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.05, now + 0.03);
    gain.gain.linearRampToValueAtTime(0, now + 0.22);
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, now);
    osc.connect(gain);
    gain.connect(player.output || ctx.destination);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
    };
    osc.start(now);
    osc.stop(now + 0.25);
  } catch (_) {
    /* the tone is a courtesy; the lookup steps on screen show the same thing */
  }
}

/**
 * The server answered a knowledge lookup the agent started without saying a
 * holding phrase. Play a quiet tone every so often until the agent speaks, so
 * the user is not left in silence.
 */
function startHoldingTone(s) {
  if (s.toneTimer || s.agentTurnOpen || s.player.playing) return;
  let played = 1;
  playTone(s.player);
  s.toneTimer = window.setInterval(() => {
    if (session !== s || played >= HOLDING_TONE_MAX) {
      stopHoldingTone(s);
      return;
    }
    played += 1;
    playTone(s.player);
  }, HOLDING_TONE_EVERY_MS);
}

function stopHoldingTone(s) {
  window.clearInterval(s.toneTimer);
  s.toneTimer = 0;
}

// Called for every agent audio frame; only the first frame of a turn is timed.
function onAgentAudioStart(s) {
  if (s.agentTurnOpen) return;
  s.agentTurnOpen = true;
  stopHoldingTone(s);
  if (!s.lastVoiceAt) return;
  turn.firstAudioMs = performance.now() - s.lastVoiceAt;
  s.latencies.push(turn.firstAudioMs);
  s.lastVoiceAt = 0;
  renderLatency(s);
}

function renderLatency(s) {
  const last = s.latencies[s.latencies.length - 1];
  const avg = s.latencies.reduce((a, b) => a + b, 0) / s.latencies.length;
  dom.speedFirst.textContent = seconds(last);
  dom.speedAvg.textContent = seconds(avg);
}

// --------------------------------------------------------------------------
// Session time limit: the server ends every session after a fixed time
// --------------------------------------------------------------------------

let restartWithMic = false; // how the "Start a new session" button reopens

function durationLabel(totalSeconds) {
  if (!totalSeconds) return "";
  if (totalSeconds % 60 === 0) {
    const minutes = totalSeconds / 60;
    return minutes === 1 ? t("minute1") : t("minutes", { n: minutes });
  }
  return t("secondsN", { n: totalSeconds });
}

function hideLimit() {
  dom.limit.hidden = true;
  dom.limit.classList.remove("limit--ended");
  dom.limitText.textContent = "";
  dom.limitCount.textContent = "";
  dom.limitRestart.hidden = true;
}

/** Start (or re-time) the countdown that warns before the session limit. */
function armLimit(s, secondsLeft) {
  window.clearTimeout(s.limitTimer);
  window.clearInterval(s.limitTick);
  s.limitTick = 0;
  s.endsAt = performance.now() + secondsLeft * 1000;
  s.limitTimer = window.setTimeout(() => {
    if (session !== s) return;
    const label = durationLabel(s.maxSeconds);
    // The sentence is announced once; the ticking count is visual only.
    const warning = label ? t("limitSoonMax", { label }) : t("limitSoon");
    if (dom.limitText.textContent !== warning) dom.limitText.textContent = warning;
    dom.limitRestart.hidden = true;
    dom.limit.classList.remove("limit--ended");
    dom.limit.hidden = false;
    tickLimit(s);
    s.limitTick = window.setInterval(() => tickLimit(s), 1000);
  }, Math.max(0, (secondsLeft - LIMIT_WARNING_S) * 1000));
}

function tickLimit(s) {
  if (session !== s) return;
  const left = Math.max(0, Math.ceil((s.endsAt - performance.now()) / 1000));
  dom.limitCount.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
}

/** The server closed the session at its time limit: not a failure, and easy to reopen. */
function endAtLimit(s) {
  const label = durationLabel(s.maxSeconds);
  restartWithMic = s.mic === "on" || s.mic === "pending";
  teardown(s);
  failed = false;
  clearError();
  addNote(t("limitNote"));
  dom.limitText.textContent = label ? t("limitEndedMax", { label }) : t("limitEnded");
  dom.limitCount.textContent = "";
  dom.limit.classList.add("limit--ended");
  dom.limitRestart.hidden = false;
  dom.limit.hidden = false;
  render();
}

function onServerText(s, raw) {
  let msg;
  try {
    msg = JSON.parse(raw);
  } catch (_) {
    return;
  }
  if (!msg || typeof msg !== "object") return;
  // A demo session never shows evidence, a logged action or a content gap, whatever
  // the script sends: those would read as real.
  if (s.demo && (msg.type === "sources" || msg.type === "action" || msg.type === "gap" || msg.type === "lookup_failed")) return;

  switch (msg.type) {
    case "pong":
      if (msg.t === s.pingSentAt && s.pingSentAt) {
        s.rtt = performance.now() - s.pingSentAt;
        s.pingSentAt = 0;
        s.pingLate = false;
        renderNet();
      }
      break;
    case "false_barge_in":
      // The server heard nobody after the last interruption: probably a noise.
      if (Number.isFinite(msg.count) && msg.count >= 0) {
        s.falseBargeIns = msg.count;
        dom.speedBarge.textContent = String(msg.count);
        if (msg.count >= 2) showHint("bargeHint");
      }
      break;
    case "ready":
      s.ready = true;
      s.reconnecting = false;
      s.sessionId = str(msg.session_id);
      // The server decides the profile (its default applies when none was asked
      // for) and whether this client should gate silence.
      s.profile = str(msg.profile);
      s.gate = msg.vad_gate === true ? new VoiceGate() : null;
      resumePress();
      window.clearTimeout(s.readyTimer);
      if (Number.isFinite(msg.max_seconds) && msg.max_seconds > 0) {
        s.maxSeconds = Math.round(msg.max_seconds);
        armLimit(s, s.maxSeconds);
      }
      for (const text of s.pendingText.splice(0)) sendText(s, text);
      s.pingSentAt = 0;
      s.pingLate = false;
      probe(s);
      render();
      break;
    case "resumption":
      // Lets this session carry on over a new connection if this one drops.
      s.resumeHandle = str(msg.handle);
      break;
    case "status":
      // The server lost its connection to the model and is resuming it.
      if (msg.state === "reconnecting") {
        s.reconnecting = true;
        releaseHold(s);
        stopHoldingTone(s);
        s.player.flush();
        s.agentTurnOpen = false;
        closeBubble("user");
        closeBubble("agent");
        hideTool();
      } else if (msg.state === "resumed") {
        s.reconnecting = false;
      }
      render();
      break;
    case "holding":
      startHoldingTone(s);
      break;
    case "transcript":
      onTranscript(msg.role, str(msg.text), msg.final === true);
      break;
    case "interrupted":
      // Barge-in: drop queued audio before anything else happens.
      s.player.flush();
      s.agentTurnOpen = false;
      stopHoldingTone(s);
      closeBubble("agent", true);
      closeBubble("user");
      finishTurn();
      render();
      break;
    case "turn_complete":
      s.agentTurnOpen = false;
      // A whole turn went through: the connection works, so retries start over.
      s.retries = 0;
      stopHoldingTone(s);
      closeBubble("user");
      closeBubble("agent");
      finishTurn();
      hideTool();
      break;
    case "tool":
      onTool(str(msg.name), msg.status);
      break;
    case "sources":
      renderSources(msg.sources);
      break;
    case "action": {
      const kind = msg.kind === "fault" || msg.kind === "plan" ? msg.kind : "ticket";
      if (kind === "plan" && planProgress) {
        planProgress.remove(); // the outcome card below replaces the progress card
        planProgress = null;
      }
      if (addAction(kind, msg.record, { prepend: true })) {
        const card = actionNode(kind, msg.record);
        card.classList.add("logged");
        const head = el("div", "logged-head");
        const done = { fault: t("loggedFault"), ticket: t("loggedTicket"), plan: `${t("planOutcome")}: ${labelFor("status", str(msg.record.status))}` };
        head.append(icon(ICON_CHECK), done[kind]);
        card.prepend(head);
        appendTranscriptItem(card);
      }
      break;
    }
    case "confirm":
      showConfirm(s, msg);
      break;
    case "plan_step":
      onPlanStep(msg);
      break;
    case "plan_refused":
      onPlanRefused(msg);
      break;
    case "confirm_done":
      closeConfirm(str(msg.id), str(msg.outcome));
      break;
    case "gap":
      onGap();
      break;
    case "lookup_failed":
      onLookupFailed();
      break;
    case "notice":
      if (msg.code === "session_ending") {
        // The server's own clock: re-time the countdown rather than show an error.
        if (Number.isFinite(msg.seconds_left) && msg.seconds_left >= 0) armLimit(s, msg.seconds_left);
        break;
      }
      showError(str(msg.message));
      break;
    case "error":
      // The server closes the socket after a fatal error; the close handler
      // keeps this message on screen instead of a generic one.
      if (msg.code === "session_limit") {
        s.limitReached = true;
        break;
      }
      s.serverError = str(msg.message) || t("agentError");
      showError(s.serverError);
      break;
    default:
      break; // unknown frame types are ignored for forward compatibility
  }
}

function sendText(s, text) {
  s.lastVoiceAt = performance.now();
  sendJson(s, { type: "text", text });
}

/** Tear down everything the session holds. */
function teardown(s) {
  s.stopping = true;
  window.clearTimeout(s.readyTimer);
  window.clearTimeout(s.limitTimer);
  window.clearInterval(s.limitTick);
  window.clearTimeout(s.retryTimer);
  window.clearInterval(s.pingTimer);
  s.micCheck = null;
  dom.micCheck.hidden = true;
  releaseHold(s);
  stopHoldingTone(s);
  if (s.capture) s.capture.stop();
  s.player.onPlayingChange = () => {};
  s.player.close();
  setAudioSession("auto");
  try {
    if (s.ws.readyState === WebSocket.OPEN) s.ws.send(JSON.stringify({ type: "end" }));
    if (s.ws.readyState === WebSocket.OPEN || s.ws.readyState === WebSocket.CONNECTING) s.ws.close(1000);
  } catch (_) {
    /* socket already gone */
  }
  if (session === s) session = null;
  closeBubble("user");
  closeBubble("agent");
  hideTool();
  if (confirmCard) closeConfirm(confirmCard.id, "expired");
}

function stop() {
  if (!session) return;
  teardown(session);
  failed = false;
  hideLimit();
  render();
}

function fail(s, message) {
  teardown(s);
  failed = true;
  hideLimit();
  showError(message);
  render();
}

// --------------------------------------------------------------------------
// Wiring
// --------------------------------------------------------------------------

dom.talk.addEventListener("click", () => {
  const action = talkAction();
  if (action === "start") start(!demo.on);
  else if (action === "mic") startMic(session);
  // Press-and-hold: releasing the button never ends the session (the End button does).
  else if (!holdMode()) stop();
});

// Press-and-hold on the microphone button: speak while it is down, by pointer or keyboard.
dom.talk.addEventListener("pointerdown", (event) => {
  if (!holdMode() || event.button > 0) return;
  talkPressed = true;
  try {
    // Keep getting the pointer's events if the finger slides off the button.
    dom.talk.setPointerCapture(event.pointerId);
  } catch (_) {
    /* pointer already gone */
  }
  // A mouse press may start audio, so the first press can open the session and be heard
  // as soon as it is ready. A touch may not until it is lifted: there the first tap
  // opens the session (the click above) and the next press is heard.
  // The same holds for a session whose microphone is not on yet (a question was typed):
  // a mouse press turns it on and is heard as soon as it is on.
  if (!session && event.pointerType === "mouse") start(true);
  else if (event.pointerType === "mouse" && talkAction() === "mic") startMic(session);
  else holdDown();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
  dom.talk.addEventListener(name, () => {
    talkPressed = false;
    holdUp();
  });
}
dom.talk.addEventListener("keydown", (event) => {
  if (!holdMode() || event.repeat || (event.key !== " " && event.key !== "Enter")) return;
  talkPressed = true;
  if (talkAction() === "mic") startMic(session);
  else holdDown();
});
dom.talk.addEventListener("keyup", (event) => {
  if (event.key !== " " && event.key !== "Enter") return;
  talkPressed = false;
  holdUp();
});
// A long press must not open the browser's context menu on phones.
dom.talk.addEventListener("contextmenu", (event) => {
  if (holdMode()) event.preventDefault();
});

dom.end.addEventListener("click", () => {
  stop();
  dom.talk.focus(); // the End button has just been hidden
});

dom.limitRestart.addEventListener("click", () => {
  hideLimit();
  if (!session) start(restartWithMic);
  (restartWithMic ? dom.talk : dom.askInput).focus();
});

// Hold-to-talk: speak while the button is down, by pointer or by keyboard.
dom.hold.addEventListener("pointerdown", (event) => {
  try {
    // Keep getting the pointer's events if the finger slides off the button.
    dom.hold.setPointerCapture(event.pointerId);
  } catch (_) {
    /* pointer already gone */
  }
  holdDown();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
  dom.hold.addEventListener(name, holdUp);
}
dom.hold.addEventListener("keydown", (event) => {
  if ((event.key === " " || event.key === "Enter") && !event.repeat) holdDown();
});
dom.hold.addEventListener("keyup", (event) => {
  if (event.key === " " || event.key === "Enter") holdUp();
});
// A long press must not open the browser's context menu on phones.
dom.hold.addEventListener("contextmenu", (event) => event.preventDefault());

// A browser may leave the audio output paused when the session was started by something
// it does not count as a tap (the "Go" key of a phone keyboard, for one). Any later touch
// or key press starts it, so a typed question is still answered aloud.
for (const kind of ["pointerdown", "touchend", "keydown"]) {
  document.addEventListener(
    kind,
    () => {
      const player = session && session.player;
      if (!player || !player.ctx) return;
      if (player.ctx.state === "suspended") player.ctx.resume().catch(() => {});
      if (player.element && player.element.paused) player.element.play().catch(() => {});
    },
    { capture: true, passive: true },
  );
}

dom.ask.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = dom.askInput.value.trim();
  if (!text) return;
  dom.askInput.value = "";
  // Typing never asks for the microphone; the talk button does.
  if (!session) start(false);
  const s = session;
  if (!s) return; // start() failed and already showed why
  // Show the typed question right away; typed text has no speech transcript.
  closeBubble("user");
  onTranscript("user", text, true, true);
  if (s.ready) sendText(s, text);
  else s.pendingText.push(text);
});

dom.alertClose.addEventListener("click", clearError);
dom.hintClose.addEventListener("click", hideHint);

// --------------------------------------------------------------------------
// Offline demo
// --------------------------------------------------------------------------

/** The demo's lines, in the page's language. */
function demoScript() {
  return {
    answer: t("demoAnswer"),
    confirmQuestion: t("demoConfirmEx"),
    confirmSay: t("demoConfirmSay"),
    faultDescription: t("demoFaultDesc"),
  };
}

function setDemo(on) {
  if (demo.on === on) return;
  if (session) stop();
  demo.on = on;
  failed = false;
  clearError();
  hideHint();
  if (on) dom.body.dataset.demo = "on";
  else delete dom.body.dataset.demo;
  dom.demoBanner.hidden = !on;
  dom.demoExample.hidden = !on;
  // Real records are not mixed into a demo.
  dom.auditPanel.hidden = on;
  dom.audit.replaceChildren();
  if (!on && dom.transcript.children.length) addNote(t("demoEnded"));
  applyLanguage(); // title, status line and the draft panel
}

dom.demoStart.addEventListener("click", () => setDemo(true));
dom.demoLeave.addEventListener("click", () => {
  setDemo(false);
  // A reload must not drop the user back into the demo.
  if (location.search.includes("demo=1")) history.replaceState(null, "", location.pathname);
  dom.talk.focus(); // the Leave button has just been hidden
});

// --------------------------------------------------------------------------
// Plan audit trail (read-only)
// --------------------------------------------------------------------------

dom.auditForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const id = planId(dom.auditId.value);
  if (id) showAudit(id);
  else dom.audit.replaceChildren(el("p", "empty", t("auditBadId")));
});

document.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-audit]");
  if (button) showAudit(button.dataset.audit);
});

// --------------------------------------------------------------------------
// Offline fault draft: written without a connection, sent only on a tap
// --------------------------------------------------------------------------

const DRAFT_FIELDS = [
  ["device_id", "draftDevice"],
  ["fault_code", "draftCode"],
  ["description", "draftDesc"],
  ["location", "draftLocation"],
];
let draftEditing = false;
let draftSending = false;
let draftNote = ""; // text key for the result of the last save or send

function renderDraft() {
  const draft = loadDraft();
  // Offered when there is no connection, and kept on screen while a draft is waiting.
  const show = !demo.on && (offline() || Boolean(draft) || draftEditing);
  dom.draftPanel.hidden = !show;
  if (!show) return;
  const saved = Boolean(draft) && !draftEditing;
  dom.draftForm.hidden = saved;
  dom.draftSaved.hidden = !saved;
  if (!saved) return;
  dom.draftFields.replaceChildren();
  for (const [name, key] of DRAFT_FIELDS) {
    if (draft[name]) dom.draftFields.append(el("dt", "", t(key)), el("dd", "", draft[name]));
  }
  dom.draftSend.disabled = offline() || draftSending;
  dom.draftEdit.disabled = dom.draftDelete.disabled = draftSending;
  const status = draftSending ? "draftSending" : draftNote || (offline() ? "draftWaiting" : "draftReady");
  dom.draftStatus.textContent = t(status);
}

function draftFromForm() {
  const fields = {};
  for (const [name] of DRAFT_FIELDS) fields[name] = dom.draftForm.elements[name].value;
  return normaliseDraft(fields);
}

dom.draftForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const draft = draftFromForm();
  if (!draftComplete(draft)) {
    showHint("draftNeed");
    return;
  }
  if (!saveDraft(draft)) {
    showHint("draftNoStore");
    return;
  }
  hideHint();
  draftEditing = false;
  draftNote = "";
  renderDraft();
});

dom.draftEdit.addEventListener("click", () => {
  const draft = loadDraft();
  if (!draft) return;
  for (const [name] of DRAFT_FIELDS) dom.draftForm.elements[name].value = draft[name];
  draftEditing = true;
  renderDraft();
});

dom.draftDelete.addEventListener("click", () => {
  clearDraft();
  dom.draftForm.reset();
  draftNote = "";
  renderDraft();
});

/** The Send tap: post the saved draft as a device fault. Never called without that tap. */
async function sendDraft() {
  const draft = loadDraft();
  if (!draft || demo.on || offline() || draftSending) return;
  draftSending = true;
  draftNote = "";
  renderDraft();
  let record = null;
  let problem = "draftFail";
  try {
    const response = await fetch("/api/faults", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(draftBody(draft)),
    });
    if (response.status === 201) record = await response.json();
    else if (response.status >= 400 && response.status < 500) problem = "draftRefused";
  } catch (_) {
    /* no connection after all: the draft stays */
  }
  draftSending = false;
  if (record && typeof record === "object" && record.id) {
    clearDraft();
    dom.draftForm.reset();
    addAction("fault", record, { prepend: true });
    addNote(t("draftSent", { id: str(record.id) }));
  } else {
    draftNote = problem;
  }
  renderDraft();
}

dom.draftSend.addEventListener("click", sendDraft);

for (const name of ["online", "offline"]) {
  window.addEventListener(name, () => {
    draftNote = "";
    renderDraft();
    render();
  });
}

// Release the microphone and tell the server when the page goes away.
window.addEventListener("pagehide", () => {
  if (session) teardown(session);
});

// Example questions on the empty screen go through the same path as typing.
dom.examples.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-q]");
  if (!button) return;
  dom.askInput.value = button.dataset.q;
  dom.ask.requestSubmit();
});

// Evidence is a rail on wide screens and a bottom sheet on phones.
function setSheet(open) {
  if (open) dom.body.dataset.sheet = "open";
  else delete dom.body.dataset.sheet;
  dom.scrim.hidden = !open;
  dom.sideOpen.setAttribute("aria-expanded", open ? "true" : "false");
}

dom.sideOpen.addEventListener("click", () => setSheet(dom.body.dataset.sheet !== "open"));
dom.sideClose.addEventListener("click", () => setSheet(false));
dom.scrim.addEventListener("click", () => setSheet(false));
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  setSheet(false);
  dom.langMenu.open = false;
});
document.addEventListener("click", (event) => {
  if (dom.langMenu.open && !dom.langMenu.contains(event.target)) dom.langMenu.open = false;
});

dom.transcript.addEventListener("click", (event) => {
  const chip = event.target.closest("button[data-cite]");
  if (!chip) return;
  const sources = answerSources.get(chip.closest(".msg"));
  if (sources) showSource(sources, Number(chip.dataset.cite));
});

dom.theme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("voice-agent.theme", next);
  } catch (_) {
    /* storage blocked */
  }
  trace.readColors();
  trace.draw(dom.body.dataset.state);
});

window.addEventListener("resize", () => trace.draw(dom.body.dataset.state));

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
    if (!response.ok) return;
    const health = await response.json();
    if (health && health.gemini_configured === false) dom.health.hidden = false;
    // The knowledge upload page is only served where okf-poc is installed.
    const pages = document.getElementById("pages");
    if (pages && health && health.intake === true) pages.hidden = false;
  } catch (_) {
    /* health is advisory; starting a session reports real failures */
  }
}

// ---- phone header: the page switch and the tools sit behind one menu button (styles.css, "phone").
const phone = window.matchMedia("(max-width: 600px)");
const menuButton = $("menu-btn");
const header = menuButton.closest(".top");
function setMenu(open) {
  header.classList.toggle("menu-open", open);
  menuButton.setAttribute("aria-expanded", String(open));
}
menuButton.addEventListener("click", () => setMenu(!header.classList.contains("menu-open")));
document.addEventListener("click", (event) => {
  if (!header.contains(event.target)) setMenu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && header.classList.contains("menu-open")) {
    setMenu(false);
    menuButton.focus();
  }
});
dom.sideOpen.addEventListener("click", () => setMenu(false));
// The Room choice moves into the menu on a phone, and back beside the talk button otherwise.
const room = dom.profile.closest(".profile");
const roomHome = room.parentNode;
const roomNext = room.nextSibling;
function placeRoom() {
  if (phone.matches) $("menu-room").append(room);
  else {
    roomHome.insertBefore(room, roomNext);
    setMenu(false);
  }
}
phone.addEventListener("change", placeRoom);
placeRoom();
// New evidence shows as a dot on the menu button while the menu is closed.
new MutationObserver(() => {
  $("menu-dot").hidden = dom.sideCount.hidden;
}).observe(dom.sideCount, { attributes: true, attributeFilter: ["hidden"] });

restoreLanguage();
restoreProfile();
syncLanguageLabel();
applyLanguage();
trace.readColors();
trace.draw("idle");
checkHealth();
// "?demo=1" opens the page straight in the offline demo.
if (new URLSearchParams(location.search).get("demo") === "1") setDemo(true);
// Keeps the page's own files so it opens without a connection (see sw.js).
if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
