/**
 * L9 正交代表曲库（9 首锁定、统一响度归一化至 -22.5 dBFS）
 * 与 9 人 × 4 轮平衡排班表（3 首 L9 曲 + 1 轮静默对照 SIL）
 *
 * 与文档《补充实验设计方案_L9正交与静默对照.md》一一对应。
 */

export const L9_TRACKS = {
  M1: {
    id: 'M1',
    code: 'T2R1B1D2',
    title: '雾中纸页 (track_1)',
    file: 'T2R1B1D2.mp3',
    factors: { T: 'T2 (80 BPM)', R: 'R1 (极简稳定)', B: 'B1 (暗暖低频)', D: 'D2 (柔和起伏)' },
    acoustic: { bpm: 81.9, centroid_hz: 771.9, dr_db: 15.9, rms_norm_db: -22.34 },
  },
  M2: {
    id: 'M2',
    code: 'T1R1B2D3',
    title: '烛光信笺 (track_2)',
    file: 'T1R1B2D3.mp3',
    factors: { T: 'T1 (65 BPM)', R: 'R1 (极简稳定)', B: 'B2 (中频自然)', D: 'D3 (较大起伏)' },
    acoustic: { bpm: 64.9, centroid_hz: 773.3, dr_db: 15.4, rms_norm_db: -22.51 },
  },
  M3: {
    id: 'M3',
    code: 'T1R1B3D1',
    title: '晨光涟漪 (track_1)',
    file: 'T1R1B3D1.mp3',
    factors: { T: 'T1 (65 BPM)', R: 'R1 (极简稳定)', B: 'B3 (清亮高频)', D: 'D1 (极平稳)' },
    acoustic: { bpm: 67.3, centroid_hz: 794.0, dr_db: 11.4, rms_norm_db: -22.55 },
  },
  M4: {
    id: 'M4',
    code: 'T2R2B1D3',
    title: '烛影书简 (track_2)',
    file: 'T2R2B1D3.mp3',
    factors: { T: 'T2 (80 BPM)', R: 'R2 (平缓流动)', B: 'B1 (暗暖低频)', D: 'D3 (较大起伏)' },
    acoustic: { bpm: 78.6, centroid_hz: 669.9, dr_db: 20.5, rms_norm_db: -22.81 },
  },
  M5: {
    id: 'M5',
    code: 'T2R2B2D1',
    title: '窗畔微光 (track_1)',
    file: 'T2R2B2D1.mp3',
    factors: { T: 'T2 (80 BPM)', R: 'R2 (平缓流动)', B: 'B2 (中频自然)', D: 'D1 (极平稳)' },
    acoustic: { bpm: 81.9, centroid_hz: 749.3, dr_db: 12.3, rms_norm_db: -22.59 },
  },
  M6: {
    id: 'M6',
    code: 'T1R2B3D2',
    title: '雾光溪语 (track_2)',
    file: 'T1R2B3D2.mp3',
    factors: { T: 'T1 (65 BPM)', R: 'R2 (平缓流动)', B: 'B3 (清亮高频)', D: 'D2 (柔和起伏)' },
    acoustic: { bpm: 66.1, centroid_hz: 707.2, dr_db: 15.2, rms_norm_db: -22.62 },
  },
  M7: {
    id: 'M7',
    code: 'T1R3B1D1',
    title: '纸页微光 (track_2)',
    file: 'T1R3B1D1.mp3',
    factors: { T: 'T1 (65 BPM)', R: 'R3 (轻柔律动)', B: 'B1 (暗暖低频)', D: 'D1 (极平稳)' },
    acoustic: { bpm: 62.7, centroid_hz: 646.9, dr_db: 18.6, rms_norm_db: -22.47 },
  },
  M8: {
    id: 'M8',
    code: 'T1R3B2D2',
    title: '灯下纸页声 (track_1)',
    file: 'T1R3B2D2.mp3',
    factors: { T: 'T1 (65 BPM)', R: 'R3 (轻柔律动)', B: 'B2 (中频自然)', D: 'D2 (柔和起伏)' },
    acoustic: { bpm: 67.3, centroid_hz: 696.4, dr_db: 17.1, rms_norm_db: -22.44 },
  },
  M9: {
    id: 'M9',
    code: 'T2R3B3D3',
    title: '晨露微光 (track_1)',
    file: 'T2R3B3D3.mp3',
    factors: { T: 'T2 (80 BPM)', R: 'R3 (轻柔律动)', B: 'B3 (清亮高频)', D: 'D3 (较大起伏)' },
    acoustic: { bpm: 78.6, centroid_hz: 792.2, dr_db: 16.6, rms_norm_db: -22.45 },
  },
  SIL: {
    id: 'SIL',
    code: 'SIL',
    title: '静默对照（无音频）',
    file: null,
    factors: { T: '—', R: '—', B: '—', D: '—' },
    acoustic: null,
  },
};

/**
 * 9 人 × 4 轮平衡排班表：
 * - 每位受试者：3 首 L9 曲 + 1 轮静默对照（SIL）
 * - 每首 L9 曲恰由 3 名不同受试者聆听，且分布于不同轮次
 * - SIL 在 4 个轮次间均衡分布（R1×2, R2×2, R3×3, R4×2）
 */
export const SUBJECT_SCHEDULES = {
  S01: ['M1', 'SIL', 'M3', 'M2'],
  S02: ['M4', 'M6', 'M5', 'SIL'],
  S03: ['M7', 'M9', 'M8', 'SIL'],
  S04: ['SIL', 'M1', 'M4', 'M7'],
  S05: ['SIL', 'M5', 'M2', 'M8'],
  S06: ['M9', 'M3', 'SIL', 'M6'],
  S07: ['M5', 'M7', 'SIL', 'M3'],
  S08: ['M6', 'M8', 'SIL', 'M1'],
  S09: ['M2', 'SIL', 'M9', 'M4'],
};

/** 默认各阶段时长（秒），与设计方案严格一致 */
export const DEFAULT_DURATIONS = {
  induce: 60,
  pre_baseline: 30,
  stimulus: 60,
  washout: 90,
  primary_window_start: 10,
  primary_window_end: 40,
};

/** 自检模式（?test=1）下的加速时长 */
export const TEST_DURATIONS = {
  induce: 2,
  pre_baseline: 2,
  stimulus: 4,
  washout: 2,
  primary_window_start: 1,
  primary_window_end: 3,
};

/** Resolve schedule slot ID ('M1'..'M9' | 'SIL') to full track info. */
export function resolveSlot(slotId) {
  return L9_TRACKS[slotId] || L9_TRACKS.SIL;
}
