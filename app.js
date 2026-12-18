import { FilesetResolver, HandLandmarker, DrawingUtils } from "./vendor/vision_bundle.mjs";
import { normalize, probsOf, flipX, makeHandVote } from "./hand.js?v=7";
import { makeActiveHandSelector } from "./active_hand.mjs?v=1";

// 판정 규칙 — 목표 자모의 최근 WIN_MS(500ms) 평균 확률이 P(0.7) 이상으로 HOLD_MS(300ms) 유지되면 통과 (손 없는 프레임은 0으로 평균). 기준값별 통과율·오통과 측정은 docs/13 '연습 판정 규칙 기준값 격자 측정'
const CFG = { CONF: 0.3, MODE: "VIDEO", P: 0.7, HOLD_MS: 300, WIN_MS: 500, SHOW_P: 0.5, FEEDBACK_MS: 1500, WRONG_MS: 600 };
// 팀 실측으로 확인된 혼동 쌍 (모양이 실제로 비슷함)
const SIMILAR = [["ㅅ", "ㅠ"], ["ㅌ", "ㄹ"], ["ㅛ", "ㅗ"], ["ㅓ", "ㅕ"]];
const $ = id => document.getElementById(id);
const q = new URLSearchParams(location.search);
const el = { video: $("video"), canvas: $("overlay"), start: $("start"), status: $("status"), ph: $("placeholder"), sub: $("subtitle"), fb: $("feedback"), hint: $("hint"), flip: $("flip"), target: $("target"), ref: $("ref"), tj: $("target-jamo"), gc: $("grid-c"), gv: $("grid-v"), hl: $("hand-left"), hr: $("hand-right") };

let started = false, model, landmarker, mode = "free", target = null, hist = [];     // hist: [{t, probs|null}]
const keys = [];                       // 자모 버튼 24개
let okSince = null, okUntil = 0, wrongSince = null;
const handVote = makeHandVote(); const activeHand = makeActiveHandSelector(); const HAND_MODE = q.get("hand") || "auto";   // auto | left | right (점검용 강제)
window.__dbg = { frames: 0, last: null };

function setMode(m) {
  mode = m; $("tab-free").setAttribute("aria-selected", m === "free"); $("tab-practice").setAttribute("aria-selected", m === "practice");
  document.body.dataset.mode = m; el.target.hidden = m !== "practice" || !target; okSince = null; okUntil = 0; wrongSince = null; render(null);
}
$("tab-free").onclick = () => setMode("free");
$("tab-practice").onclick = () => setMode("practice");
function buildGrid() {
  for (const j of model.classes) {
    const b = document.createElement("button"); b.textContent = j; b.setAttribute("aria-pressed", "false");
    b.onclick = () => { target = j; setMode("practice"); el.tj.textContent = j; el.ref.src = `ref/u${j.codePointAt(0).toString(16).padStart(4, "0")}.jpg`; keys.forEach(c => c.setAttribute("aria-pressed", c === b)); };
    keys.push(b); (j.codePointAt(0) < 0x314f ? el.gc : el.gv).appendChild(b);
  }
}

async function init() {
  el.status.textContent = "모델을 불러오는 중…";
  model = await (await fetch("model.json?v=7")).json(); buildGrid();
  const fileset = await FilesetResolver.forVisionTasks("./vendor");
  const C = +(q.get("conf") || CFG.CONF);
  const opts = d => ({ baseOptions: { modelAssetPath: "./vendor/hand_landmarker.task", delegate: d }, runningMode: q.get("mode") || CFG.MODE, numHands: 2, minHandDetectionConfidence: C, minHandPresenceConfidence: C, minTrackingConfidence: C });
  try { landmarker = await HandLandmarker.createFromOptions(fileset, opts(q.get("cpu") ? "CPU" : "GPU")); }
  catch (e) { console.warn("GPU 실패 → CPU", e); landmarker = await HandLandmarker.createFromOptions(fileset, opts("CPU")); }
  el.status.textContent = "준비됐어요.";
}

async function startCamera() {
  el.start.disabled = true; el.status.textContent = "카메라를 켜는 중…";
  try {
    if (q.get("src")) { el.video.src = q.get("src"); el.video.loop = true; await el.video.play(); }       // 점검용: 파일 재생
    else { el.video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }); await el.video.play(); }
  } catch (e) { el.start.disabled = false; el.status.textContent = "카메라를 켤 수 없어요: " + (e.name === "NotAllowedError" ? "권한을 허용해 주세요." : e.message); return; }
  el.ph.classList.add("hide"); started = true; loop();
}

let lastTs = -1;
function loop() {
  const v = el.video;
  if (v.readyState >= 2 && v.currentTime !== lastTs) {
    lastTs = v.currentTime; const now = performance.now(); const w = v.videoWidth, h = v.videoHeight;
    const res = (q.get("mode") || CFG.MODE) === "IMAGE" ? landmarker.detect(v) : landmarker.detectForVideo(v, now);   // 거울 처리 안 한 원본 프레임 → 학습 영상과 같은 방향
    const choice = activeHand.select(res.landmarks || [], w, h, now);
    const lm = res.landmarks?.[choice.index];
    let probs = null, isRight = false, feat = null;
    const label = res.handedness?.[choice.index]?.[0]?.categoryName;
    if (choice.switched) { handVote.reset(); hist = []; okSince = null; wrongSince = null; }
    const voted = handVote.push(lm ? label : undefined, now);
    if (lm) { isRight = HAND_MODE === "right" ? true : HAND_MODE === "left" ? false : voted; feat = normalize(lm, w, h); if (isRight) feat = flipX(feat); probs = probsOf(model, feat); }
    setHand(lm ? (isRight ? "right" : "left") : null);
    hist.push({ t: now, probs }); while (hist.length && now - hist[0].t > CFG.WIN_MS) hist.shift();
    draw(lm, w, h); window.__dbg.frames++; if (q.get("log")) (window.__dbg.log ??= []).push([+v.currentTime.toFixed(3), probs ? probs.indexOf(Math.max(...probs)) : -1, probs ? +Math.max(...probs).toFixed(3) : 0, feat ? feat.map(x => +x.toFixed(4)) : null, isRight ? 1 : 0]); window.__dbg.last = { probs, hand: label, flipped: isRight, selectedIndex: choice.index, detectedHands: res.landmarks?.length || 0, selectedCenter: lm ? { x: lm.reduce((sum,p)=>sum+p.x,0)/lm.length, y: lm.reduce((sum,p)=>sum+p.y,0)/lm.length } : null };
    update(now, probs);
  }
  (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(loop) : requestAnimationFrame(loop));
}

function setHand(side) { el.hl.classList.toggle("on", side === "left"); el.hr.classList.toggle("on", side === "right"); }

function draw(lm, w, h) {
  const c = el.canvas; if (c.width !== w) { c.width = w; c.height = h; }
  const g = c.getContext("2d"); g.clearRect(0, 0, w, h); if (!lm) return;
  const du = new DrawingUtils(g); du.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#ffffff", lineWidth: 3 }); du.drawLandmarks(lm, { color: "#ff5a4d", radius: 3 });
}

function avg() {                           // 최근 WIN_MS 평균 확률 (손 없는 프레임은 0)
  const a = new Array(model.classes.length).fill(0), n = hist.length || 1;
  for (const f of hist) if (f.probs) f.probs.forEach((p, i) => a[i] += p / n);
  return a;
}
function top2(a) { const o = a.map((p, i) => [p, i]).sort((x, y) => y[0] - x[0]); return [o[0], o[1]]; }

function update(now, probs) {
  const a = avg(), [t1, t2] = top2(a), hasHand = !!probs;
  let sub = null, hint = "";
  if (hasHand && t1[0] >= CFG.SHOW_P) sub = model.classes[t1[1]];
  if (hasHand && sub) { const s = SIMILAR.find(p => p.includes(sub) && p.includes(model.classes[t2[1]])); if (s && t2[0] >= 0.2) hint = `${s[0]} / ${s[1]} 은(는) 모양이 비슷해요`; }
  render(sub, hasHand, hint);
  if (mode !== "practice" || !target) { if (mode === "practice") setFb("wait", "연습할 자모를 골라 보세요"); else setFb("", ""); return; }
  const ti = model.classes.indexOf(target);
  if (now < okUntil) return;                                          // 맞춘 직후 잠깐 결과 유지
  if (!hasHand) { okSince = wrongSince = null; setFb("wait", "손을 보여주세요"); return; }
  // 최근 WIN_MS 평균으로 판정: 한 프레임 흔들림에 유지 시간이 끊기지 않게 (docs/14 4-4)
  if (a[ti] >= CFG.P) { okSince ??= now; wrongSince = null; if (now - okSince >= CFG.HOLD_MS) { setFb("ok", `맞아요! ${target}`); okUntil = now + CFG.FEEDBACK_MS; okSince = null; } else setFb("wait", "좋아요, 그대로 잠깐…"); return; }
  okSince = null;
  if (t1[0] >= CFG.SHOW_P && t1[1] !== ti) { wrongSince ??= now; if (now - wrongSince >= CFG.WRONG_MS) setFb("bad", `아니에요 — 지금은 ‘${model.classes[t1[1]]}’로 보여요`); }
  else { wrongSince = null; setFb("wait", `‘${target}’을(를) 해보세요`); }
}
function render(sub, hasHand = false, hint = "") {
  if (sub) { el.sub.className = ""; el.sub.textContent = sub; } else { el.sub.className = "dim"; el.sub.textContent = !started ? "대기 중" : hasHand ? "…" : "손을 보여주세요"; }
  keys.forEach(b => b.classList.toggle("hit", b.textContent === sub));
  el.hint.textContent = hint;
}
function setFb(cls, text) { if (el.fb.className !== cls) el.fb.className = cls; if (el.fb.textContent !== text) el.fb.textContent = text; }

el.start.onclick = startCamera;
el.start.disabled = true;
init().then(() => { el.start.disabled = false; if (q.get("auto")) startCamera(); }).catch(e => { el.status.textContent = "불러오기 실패: " + e.message; console.error(e); });

// 점검용: 확률 벡터를 직접 넣어 판정 로직을 시험 (카메라 없이). 앱 동작에는 영향 없음.
window.__feed = (probs, now) => { hist.push({ t: now, probs }); while (hist.length && now - hist[0].t > CFG.WIN_MS) hist.shift(); update(now, probs); return { sub: el.sub.textContent, fb: el.fb.textContent, hint: el.hint.textContent }; };

// 참고 사진 좌우: 기본은 원본 방향, 버튼으로 바꾸고 기억함
let refFlip = localStorage.getItem("refFlip2") === "1";
const applyFlip = () => el.ref.classList.toggle("flip", refFlip); applyFlip();
el.flip.onclick = () => { refFlip = !refFlip; localStorage.setItem("refFlip2", refFlip ? "1" : "0"); applyFlip(); };
