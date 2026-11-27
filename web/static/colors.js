// Colour scales tuned for a dark map: value rises with lightness, so a field reads without a legend.
export const SCALES = {
  rain:     [[0, "#0F1E30"], [0.06, "#123D52"], [0.25, "#167079"], [0.5, "#2FAE9F"], [0.75, "#9BE0B0"], [1, "#F4F7C6"]],
  temp:     [[0, "#2A3C8F"], [0.25, "#3B8EC4"], [0.45, "#8CD1C0"], [0.6, "#F0E2A0"], [0.8, "#F0964A"], [1, "#C8303A"]],
  moisture: [[0, "#122438"], [0.3, "#1D557E"], [0.6, "#3AA0D2"], [1, "#C4EEFF"]],
  pressure: [[0, "#3B1F5C"], [0.35, "#6A4C93"], [0.65, "#B77FB6"], [1, "#F3D9E6"]],
  wind:     [[0, "#10203A"], [0.3, "#2C4F7C"], [0.6, "#5E8FC4"], [1, "#DCE9F7"]],
  diff:     [[0, "#3E7BE0"], [0.25, "#2A4E86"], [0.5, "#132338"], [0.75, "#8A4630"], [1, "#F0663C"]],
  soil:     [[0, "#6B4423"], [0.3, "#A9773F"], [0.5, "#D9C38A"], [0.7, "#5FB08A"], [1, "#1F8A78"]],
  stress:   [[0, "#14283C"], [0.35, "#4E5A3A"], [0.65, "#D99A33"], [1, "#E8513E"]],
  heat:     [[0, "#14283C"], [0.4, "#7A3B2E"], [0.75, "#E0703A"], [1, "#FFD28A"]],
  chance:   [[0, "#0F1E30"], [0.2, "#14475A"], [0.5, "#24928E"], [0.8, "#7AD7B5"], [1, "#E9FBD5"]],
  heatchance: [[0, "#0F1E30"], [0.3, "#5A2E2A"], [0.65, "#D2642E"], [1, "#FFD28A"]],
  spread:   [[0, "#0F1E30"], [0.4, "#463A7A"], [0.75, "#9A71C9"], [1, "#EBD9FF"]],
  flood:    [[0, "#0F1E30"], [1, "#4FA3F7"]],
  influence: [[0, "#0F1E30"], [0.3, "#22336A"], [0.6, "#5468CF"], [0.85, "#A6B7FF"], [1, "#F3F5FF"]],
};
export const IMD = { names: ["Large excess", "Excess", "Normal", "Deficient", "Large deficient"],
                     colors: ["#2F6FD6", "#7FB2EE", "#3A4D63", "#E39A5B", "#D9472F"] };

const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

export function lut(scale, n = 256) {
  const out = new Uint8ClampedArray(n * 3);
  for (let k = 0; k < n; k++) {
    const x = k / (n - 1);
    let s = 0;
    while (s < scale.length - 2 && x > scale[s + 1][0]) s++;
    const [p0, c0] = scale[s], [p1, c1] = scale[s + 1];
    const t = p1 === p0 ? 0 : Math.min(1, Math.max(0, (x - p0) / (p1 - p0)));
    const a = hex(c0), b = hex(c1);
    for (let c = 0; c < 3; c++) out[k * 3 + c] = a[c] + t * (b[c] - a[c]);
  }
  return out;
}

export const gradientCss = scale => `linear-gradient(90deg, ${scale.map(([p, c]) => `${c} ${p * 100}%`).join(", ")})`;
