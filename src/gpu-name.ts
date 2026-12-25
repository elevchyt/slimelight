/** The graphics card's name in plain words, for example "NVIDIA GeForce GTX 1650". */
export function gpuName(vendor: string): string {
  const brands: Record<string, string> = {
    nvidia: 'NVIDIA GPU', amd: 'AMD GPU', intel: 'Intel GPU', apple: 'Apple GPU',
    qualcomm: 'Adreno GPU', arm: 'Mali GPU', 'img-tec': 'PowerVR GPU',
  }
  const brand = brands[vendor.toLowerCase()]

  const gl = document.createElement('canvas').getContext('webgl2')
  const info = gl?.getExtension('WEBGL_debug_renderer_info')
  const raw = String(gl?.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? '')
  gl?.getExtension('WEBGL_lose_context')?.loseContext()
  if (/swiftshader|llvmpipe|basic render/i.test(raw)) return brand ?? 'software renderer'

  // Desktop browsers wrap it: "ANGLE (NVIDIA, NVIDIA GeForce GTX 1650/PCIe/SSE2, OpenGL 4.5.0)"
  const wrapped = raw.match(/^ANGLE \([^,]+, (.+), [^,]+\)$/)?.[1] ?? raw
  const name = wrapped
    .replace(/^ANGLE Metal Renderer: /, '')
    .replace(/^Vulkan [\d.]+ \((.+)\)$/, '$1')
    .replace(/\(0x[0-9a-f]+\)/gi, '')
    .replace(/\/PCIe.*|\/SSE2| Direct3D.*|, or similar|\((TM|R)\)/gi, '')
    .replace(/^(NVIDIA) NVIDIA /, '$1 ')
    .replace(/\s+/g, ' ')
    .trim()

  // On laptops with two GPUs, WebGL and WebGPU can run on different ones.
  const sameChip = !brand || name.toLowerCase().includes(brand.split(' ')[0].toLowerCase())
  if (!sameChip || !name || name.length > 42 || /^(webkit webgl|mozilla)$/i.test(name)) return brand ?? 'GPU'
  return name
}
