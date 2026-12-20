import { invoke } from '@tauri-apps/api/core'
import type { Config } from '../types'

export interface BenchmarkSummary {
  fps_mean: number
  frametime_p95_ms: number
  frametime_p99_ms: number
}

export interface BenchmarkVariant {
  resolution: string
  profile: string
  upscaler: string
  upscalerMode: string
  textureDetail: string
}

/** One VIrage run as the launcher keeps it. Dates and durations are in seconds. */
export interface BenchmarkRun {
  id: string
  batch: string
  variant: number
  repeat: number
  warmup: boolean
  warmed: boolean
  started: number
  duration: number | null
  track: string
  status: string
  message: string | null
  settings: Record<string, string>
  vodka: string
  virage: string
  adapter: string | null
  trackHash: string | null
  summary: BenchmarkSummary | null
  passes: { name: string; summary: BenchmarkSummary | null }[]
}

export interface BenchmarkOverview {
  active: boolean
  cacheReady: boolean
  virageInstalled: boolean
  downloading: boolean
  virageVersion: string | null
  runs: BenchmarkRun[]
}

export interface BenchmarkRequest {
  track: string
  repeats: number
  warmup: boolean
  uncapped: boolean
  variants: BenchmarkVariant[]
}

export const benchmarkHistory = (cacheDir: string) => invoke<BenchmarkOverview>('benchmark_history', { cacheDir })
export const openBenchmarkRun = (id: string) => invoke<void>('open_benchmark_run', { id })
export const deleteBenchmarkRun = (id: string) => invoke<void>('delete_benchmark_run', { id })
export const startBenchmark = (config: Config, request: BenchmarkRequest) =>
  invoke<void>('start_benchmark', { config, request })
export const stopBenchmark = () => invoke<void>('stop_benchmark')
export const saveBenchmarkReport = (png: number[]) => invoke<boolean>('save_benchmark_report', { png })
