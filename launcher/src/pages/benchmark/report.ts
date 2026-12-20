import type { BenchmarkRun, BenchmarkSummary } from '../../api/benchmark'
import virageIcon from '../../assets/virage-icon.png'

export interface ReportLocale {
  title: string
  credit: string
  failure: string
  track: string
  /** The chart's three groups: mean FPS, FPS at the p95 frame time, FPS at the p99 frame time. */
  metrics: [string, string, string]
  name: (run: BenchmarkRun) => string
  number: (value: number) => string
  settings: (run: BenchmarkRun) => string[]
}

export type Measured = BenchmarkRun & { summary: BenchmarkSummary }

const WIDTH = 1440
const HEIGHT = 810
const MARGIN = 52
const SERIES = ['#60a5fa', '#c084fc']

function fpsAt(ms: number): number {
  const fps = ms > 0 ? 1000 / ms : 0
  return Number.isFinite(fps) ? fps : 0
}

/** The launcher's current palette, so the report matches the theme in use. */
function palette() {
  const style = getComputedStyle(document.documentElement)
  const token = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback
  return {
    bg: token('--bg', '#0c0b0a'),
    raised: token('--bg-elevated', '#141210'),
    surface: token('--surface', '#1c1917'),
    border: token('--border', '#2a2522'),
    fg: token('--fg', '#f5f2ee'),
    muted: token('--fg-muted', '#a89f96'),
    subtle: token('--fg-subtle', '#736a62'),
    accent: token('--accent', '#f97316'),
    display: token('--font-display', '"Segoe UI Variable Display", "Segoe UI", sans-serif'),
    sans: token('--font-sans', '"Segoe UI", sans-serif'),
  }
}

/** A fixed 16:9 picture: the runs on the left, a chart of their frame rates on the right. */
export async function renderReport(
  runs: readonly Measured[],
  locale: ReportLocale,
): Promise<{ blob: Blob; canvas: HTMLCanvasElement }> {
  const icon = new Image()
  icon.src = virageIcon
  await icon.decode()
  const theme = palette()
  const colors = [theme.accent, ...SERIES]
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')
  if (!context) throw new Error(locale.failure)
  canvas.width = WIDTH * 2
  canvas.height = HEIGHT * 2
  context.scale(2, 2)
  const ctx = context

  function text(value: string, x: number, y: number, font: string, color: string): void {
    ctx.font = font
    ctx.fillStyle = color
    ctx.fillText(value, x, y)
  }

  /** Breaks the items into lines that fit; never cuts a value. */
  function wrap(items: string[], font: string, width: number): string[] {
    ctx.font = font
    const lines: string[] = []
    let current = ''
    for (const item of items) {
      const next = current ? current + '  ·  ' + item : item
      if (current && ctx.measureText(next).width > width) {
        lines.push(current)
        current = item
      } else current = next
    }
    if (current) lines.push(current)
    return lines
  }

  function panel(x: number, y: number, width: number, height: number, fill: string): void {
    ctx.fillStyle = fill
    ctx.strokeStyle = theme.border
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.roundRect(x + 0.5, y + 0.5, width - 1, height - 1, 10)
    ctx.fill()
    ctx.stroke()
  }

  ctx.fillStyle = theme.bg
  ctx.fillRect(0, 0, WIDTH, HEIGHT)
  ctx.fillStyle = theme.accent
  ctx.fillRect(0, 0, WIDTH, 4)

  // Header: VODKA's mark and name, then the title.
  const mark = 56
  // The same mark as the launcher title bar: a rounded square with the V cut out.
  ctx.save()
  ctx.translate(MARGIN, 36)
  ctx.scale(mark / 363, mark / 363)
  ctx.translate(-588, -545)
  const square = new Path2D('M588 630Q588 545 673 545H863Q948 545 948 630V823Q948 908 863 908H673Q588 908 588 823Z')
  square.addPath(new Path2D('M622 644Q615 621 636 621H690Q708 621 715 640L766 780L825 655Q852 585 916 612Q929 619 922 632Q858 618 835 671Q882 637 907 666Q868 655 814 716Q865 681 893 696Q853 696 798 766Q830 734 875 732L818 841Q807 861 790 861H749Q721 861 708 831Z'))
  ctx.fillStyle = theme.accent
  ctx.fill(square, 'evenodd')
  ctx.restore()
  const headX = MARGIN + mark + 14
  text('VODKA', headX, 66, `700 30px ${theme.display}`, theme.fg)
  text(`${locale.title} · ${locale.track}`, headX, 96, `600 20px ${theme.display}`, theme.muted)

  // Run cards on the left.
  const cardsWidth = 700
  const top = 132
  const bottom = HEIGHT - 92
  const gap = 14
  const cardHeight = (bottom - top - gap * (runs.length - 1)) / Math.max(runs.length, 1)
  runs.forEach((run, index) => {
    const color = colors[index] ?? theme.fg
    const y = top + index * (cardHeight + gap)
    panel(MARGIN, y, cardsWidth, cardHeight, theme.raised)
    ctx.fillStyle = color
    ctx.fillRect(MARGIN + 1, y + 16, 4, cardHeight - 32)
    const x = MARGIN + 26
    const inner = cardsWidth - 52
    text(locale.name(run), x, y + 34, `650 20px ${theme.display}`, theme.fg)
    const { fps_mean: fps, frametime_p95_ms: p95, frametime_p99_ms: p99 } = run.summary
    text(`${locale.number(fps)} FPS`, x, y + 74, `700 32px ${theme.display}`, color)
    text(`P95  ${locale.number(p95)} ms`, x + 260, y + 72, `600 18px ${theme.sans}`, theme.fg)
    text(`P99  ${locale.number(p99)} ms`, x + 450, y + 72, `600 18px ${theme.sans}`, theme.fg)
    const meta = [`VODKA ${run.vodka}`, `VIrage ${run.virage}`, ...(run.adapter ? [run.adapter] : [])]
    // Shrink the type until the settings and versions fit the card: nothing is cut.
    let size = 16
    let settings: string[] = []
    let about: string[] = []
    for (; size > 11; size--) {
      settings = wrap(locale.settings(run), `${size}px ${theme.sans}`, inner)
      about = wrap(meta, `${size - 1}px ${theme.sans}`, inner)
      if (100 + (settings.length + about.length) * (size + 6) <= cardHeight - 8) break
    }
    let line = y + 104
    for (const value of settings) {
      text(value, x, line, `${size}px ${theme.sans}`, theme.fg)
      line += size + 6
    }
    for (const value of about) {
      text(value, x, line, `${size - 1}px ${theme.sans}`, theme.muted)
      line += size + 6
    }
  })

  // The chart on the right: one group per measure, one bar per run, all in frames a second.
  const chartX = MARGIN + cardsWidth + 40
  const chartWidth = WIDTH - MARGIN - chartX
  panel(chartX, top, chartWidth, bottom - top, theme.raised)
  const values = runs.map(run => [
    run.summary.fps_mean,
    fpsAt(run.summary.frametime_p95_ms),
    fpsAt(run.summary.frametime_p99_ms),
  ])
  const peak = Math.max(...values.flat(), 1)
  const step = peak > 500 ? Math.ceil(peak / 10) : peak > 200 ? 50 : peak > 80 ? 20 : 10
  const scale = Math.ceil(peak / step) * step
  const plotX = chartX + 58
  const plotTop = top + 48
  const plotBottom = bottom - 56
  const plotWidth = chartWidth - 82
  ctx.textAlign = 'right'
  for (let tick = 0; tick <= scale; tick += step) {
    const y = plotBottom - ((plotBottom - plotTop) * tick) / scale
    ctx.fillStyle = theme.border
    ctx.fillRect(plotX, y, plotWidth, 1)
    text(String(tick), plotX - 10, y + 5, `13px ${theme.sans}`, theme.subtle)
  }
  ctx.textAlign = 'left'
  text('FPS', chartX + 20, top + 28, `700 14px ${theme.sans}`, theme.muted)
  const groupWidth = plotWidth / 3
  const barWidth = Math.min(54, (groupWidth - 36) / runs.length)
  locale.metrics.forEach((label, group) => {
    const groupX = plotX + group * groupWidth + (groupWidth - barWidth * runs.length - 6 * (runs.length - 1)) / 2
    ctx.textAlign = 'center'
    values.forEach((row, index) => {
      const value = row[group] ?? 0
      const height = ((plotBottom - plotTop) * value) / scale
      const x = groupX + index * (barWidth + 6)
      ctx.fillStyle = colors[index] ?? theme.fg
      ctx.beginPath()
      ctx.roundRect(x, plotBottom - height, barWidth, height, [4, 4, 0, 0])
      ctx.fill()
      text(locale.number(Math.round(value * 10) / 10), x + barWidth / 2, plotBottom - height - 8,
        `700 13px ${theme.sans}`, theme.fg)
    })
    text(label, plotX + group * groupWidth + groupWidth / 2, plotBottom + 28, `600 14px ${theme.sans}`, theme.fg)
    ctx.textAlign = 'left'
  })

  // Footer: VIrage's icon, then the credit and its link.
  const iconSize = 44
  ctx.drawImage(icon, MARGIN, HEIGHT - 72, iconSize, iconSize)
  const footX = MARGIN + iconSize + 14
  text(locale.credit + '  ·  The VIrage Team  ·  GPLv3+', footX, HEIGHT - 52, `700 16px ${theme.sans}`, theme.fg)
  text('https://github.com/VIrage-bench/VIrage', footX, HEIGHT - 30, `15px ${theme.sans}`, theme.accent)

  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => (blob ? resolve({ blob, canvas }) : reject(new Error(locale.failure))), 'image/png')
  })
}
