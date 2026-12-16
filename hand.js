// 지화 분류기 계산부 (브라우저·node 공용). Python pilot_landmarks.normalize + 학습한 MLP와 같은 계산.
// 입력: MediaPipe 정규화 좌표 21개 [{x,y,z}] (x는 가로폭, y는 세로높이로 나눈 값) + 영상 실제 크기 w,h
export function normalize(lm, w, h) {
  const pts = lm.map(q => [q.x * w, q.y * h, q.z * w]);
  const [wx, wy, wz] = pts[0];
  let scale = 0;
  for (const [x, y] of pts) scale = Math.max(scale, Math.hypot(x - wx, y - wy));
  if (!scale) scale = 1;
  const f = [];
  for (const [x, y, z] of pts) f.push((x - wx) / scale, (y - wy) / scale, (z - wz) / scale);
  return f;
}
export function logits(model, f) {
  let a = f.map((v, i) => (v - model.mean[i]) / model.std[i]);
  model.layers.forEach((L, k) => {
    a = L.W.map((row, o) => { let s = L.b[o]; for (let i = 0; i < row.length; i++) s += row[i] * a[i]; return s; });
    if (k < model.layers.length - 1) a = a.map(v => Math.max(0, v));
  });
  return a;
}
export function softmax(z) {
  const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((p, c) => p + c, 0);
  return e.map(v => v / s);
}
// 앙상블: model.members(각자 mean/std/layers)가 있으면 멤버별 softmax 확률을 평균, 없으면 단일 모델(옛 model.json 형식도 그대로 동작)
export function probsOf(model, f) {
  if (!model.members) return softmax(logits(model, f));
  const ps = model.members.map(m => softmax(logits(m, f)));
  return ps[0].map((_, i) => ps.reduce((s, p) => s + p[i], 0) / ps.length);
}
export function predict(model, lm, w, h) {
  const p = probsOf(model, normalize(lm, w, h));
  let b = 0; p.forEach((v, i) => { if (v > p[b]) b = i; });
  return { label: model.classes[b], prob: p[b], probs: p };
}

// 오른손 자동 반전. 브라우저용 MediaPipe(Tasks API)는 거울 처리 안 한 원본 프레임에서 사용자의 오른손을 "Right", 왼손을 "Left"로 돌려준다
// (영상 재생 실측: 왼손 A는 반전 100%로 잡혀 이 규칙이 확정됨). 파이썬 legacy 추출 CSV의 hand 열은 정반대이니 그쪽을 근거로 삼지 말 것.
// 왼손 영상에도 반대 라벨 오판정이 1~4% 섞여 있어 프레임 하나로 정하지 않고 최근 votes개의 다수결로 정한다.
export function flipX(f) { const g = f.slice(); for (let i = 0; i < g.length; i += 3) g[i] = -g[i]; return g; }
export function makeHandVote(votes = 7, gapMs = 1000) {
  let h = [], lastT = -Infinity;                                   // h: true = 사용자의 오른손으로 판정된 프레임
  return {
    push(label, now) {                                             // label: "Right" | "Left" | undefined(손 없음)
      if (now - lastT > gapMs) h = [];                              // 손이 한참 안 보였으면 새로 시작
      if (label) { lastT = now; h.push(label === "Right"); if (h.length > votes) h.shift(); }
      return h.filter(Boolean).length * 2 > h.length;               // 과반이 오른손이면 true (동수면 왼손 = 기본)
    },
    reset() { h = []; lastT = -Infinity; },
  };
}
