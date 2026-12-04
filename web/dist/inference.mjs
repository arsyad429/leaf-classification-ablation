const hsvShift = 12;
const hsvRound = 1 << (hsvShift - 1);
const saturationScale = Float64Array.from({length: 256}, (_, i) => i ? Math.round((255 << hsvShift) / i) : 0);
const hueScale = Float64Array.from({length: 256}, (_, i) => i ? Math.round((180 << hsvShift) / (6 * i)) : 0);

export function extractFeatures({data, width, height}, bins) {
  const channels = bins.map(count => Array(count).fill(0));
  const pixels = width * height;
  const gray = new Uint8Array(pixels);
  const saturation = new Uint8Array(pixels);
  const value = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i++) {
    const [r, g, b] = [data[i * 4], data[i * 4 + 1], data[i * 4 + 2]];
    const max = Math.max(r, g, b);
    const diff = max - Math.min(r, g, b);
    const s = (diff * saturationScale[max] + hsvRound) >> hsvShift;
    const sector = max === r ? g - b : max === g ? b - r + 2 * diff : r - g + 4 * diff;
    let h = (sector * hueScale[diff] + hsvRound) >> hsvShift;
    if (h < 0) h += 180;
    channels[0][Math.floor(h * bins[0] / 180)]++;
    channels[1][Math.floor(s * bins[1] / 256)]++;
    channels[2][Math.floor(max * bins[2] / 256)]++;
    saturation[i] = s;
    value[i] = max;
    gray[i] = (9798 * r + 19235 * g + 3735 * b + 16384) >> 15;
  }
  const color = channels.flatMap(channel => channel.map(count => count / pixels));
  for (const plane of [saturation, value]) {
    let total = 0;
    for (const byte of plane) total += byte;
    const mean = total / pixels / 255;
    let power2 = 0;
    let power3 = 0;
    for (const byte of plane) {
      const delta = byte / 255 - mean;
      power2 += delta * delta;
      power3 += delta * delta * delta;
    }
    const sd = Math.sqrt(power2 / pixels);
    color.push(mean, sd, sd > 1e-8 ? power3 / pixels / sd ** 3 : 0);
  }

  // The notebook erodes the full-image feature mask by four pixels on each edge.
  if (width < 9 || height < 9) return color.concat(Array(10).fill(NaN));
  const orientations = Array(8).fill(0);
  const area = (width - 8) * (height - 8);
  let magnitudeSum = 0;
  let magnitudeSquaredSum = 0;
  for (let y = 4; y < height - 4; y++) {
    for (let x = 4; x < width - 4; x++) {
      const i = y * width + x;
      const a = gray[i - width - 1], b = gray[i - width], c = gray[i - width + 1];
      const d = gray[i - 1], e = gray[i + 1];
      const f = gray[i + width - 1], g = gray[i + width], h = gray[i + width + 1];
      const gx = c + 2 * e + h - a - 2 * d - f;
      const gy = f + 2 * g + h - a - 2 * b - c;
      const magnitude = Math.hypot(gx, gy);
      // NumPy's float32 degree conversion leaves the negative x-axis just below 180.
      const angle = gy === 0 && gx < 0 ? 179.99998 : (Math.atan2(gy, gx) * 180 / Math.PI + 180) % 180;
      orientations[Math.min(7, Math.floor(angle / 22.5))] += magnitude;
      magnitudeSum += magnitude;
      magnitudeSquaredSum += magnitude * magnitude;
    }
  }
  const meanMagnitude = magnitudeSum / area;
  const deviation = Math.sqrt(Math.max(0, magnitudeSquaredSum / area - meanMagnitude ** 2));
  return color.concat(meanMagnitude, deviation, orientations.map(value => value / Math.max(magnitudeSum, 1e-12)));
}

export function classify(data, model) {
  const features = data.map((value, index) =>
    ((Number.isFinite(value) ? value : model.median[index]) - model.mean[index]) / model.scale[index]);
  const kernels = model.support.map(vector => {
    let distance = 0;
    for (let i = 0; i < vector.length; i++) distance += (features[i] - vector[i]) ** 2;
    return Math.exp(-model.gamma * distance);
  });
  const starts = [0];
  for (const n of model.counts) starts.push(starts.at(-1) + n);
  const votes = model.labels.map(() => 0);
  let pair = 0;
  for (let a = 0; a < votes.length; a++) {
    for (let b = a + 1; b < votes.length; b++) {
      let decision = model.intercept[pair++];
      for (let k = starts[a]; k < starts[a + 1]; k++) decision += model.coefficients[b - 1][k] * kernels[k];
      for (let k = starts[b]; k < starts[b + 1]; k++) decision += model.coefficients[a][k] * kernels[k];
      votes[decision > 0 ? a : b]++;
    }
  }
  return model.labels.map((label, i) => ({label, votes: votes[i]})).sort((a, b) => b.votes - a.votes);
}

export async function classifyImage(source, model) {
  const response = await fetch(source);
  if (!response.ok) throw new Error("Image loading failed");
  const photo = await createImageBitmap(await response.blob(), {colorSpaceConversion: "none"});
  try {
    const scale = Math.min(1, model.maxSide / Math.max(photo.width, photo.height));
    const width = Math.max(1, Math.round(photo.width * scale));
    const height = Math.max(1, Math.round(photo.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", {willReadFrequently: true});
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(photo, 0, 0, width, height);
    return classify(extractFeatures(ctx.getImageData(0, 0, width, height), model.bins), model);
  } finally {
    photo.close();
  }
}
