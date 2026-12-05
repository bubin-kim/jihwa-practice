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
export function predict(model, lm, w, h) {
  const p = softmax(logits(model, normalize(lm, w, h)));
  let b = 0; p.forEach((v, i) => { if (v > p[b]) b = i; });
  return { label: model.classes[b], prob: p[b], probs: p };
}
