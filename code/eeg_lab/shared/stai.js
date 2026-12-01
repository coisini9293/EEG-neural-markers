/**
 * STAI-ish 6-item state anxiety short form (1–5 Likert).
 * Items 1,3,5 are reverse-scored (calm/positive wording).
 */

export const STAI_ITEMS = [
  { id: 1, text: '我感到平静。', reverse: true },
  { id: 2, text: '我感到紧张。', reverse: false },
  { id: 3, text: '我感到安心。', reverse: true },
  { id: 4, text: '我感到焦虑。', reverse: false },
  { id: 5, text: '我感到放松。', reverse: true },
  { id: 6, text: '我感到心烦意乱。', reverse: false },
];

export const LIKERT_LABELS = [
  { value: 1, label: '完全没有' },
  { value: 2, label: '有一点' },
  { value: 3, label: '中等程度' },
  { value: 4, label: '比较明显' },
  { value: 5, label: '非常明显' },
];

/** Score raw answers {itemId: 1..5} → total (6–30). Higher = more anxiety. */
export function scoreSTAI(answers) {
  let total = 0;
  const detail = [];
  for (const item of STAI_ITEMS) {
    const raw = Number(answers[item.id]);
    if (!Number.isFinite(raw) || raw < 1 || raw > 5) {
      return { total: null, detail, complete: false };
    }
    const scored = item.reverse ? 6 - raw : raw;
    total += scored;
    detail.push({ id: item.id, raw, scored, reverse: item.reverse });
  }
  return { total, detail, complete: true };
}

/**
 * Mount STAI form into container. Returns { getAnswers, isComplete, destroy }.
 */
export function mountSTAIForm(container, { title = '状态焦虑简表', onChange } = {}) {
  container.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = 'form-panel stai-form';
  wrap.innerHTML = `
    <h3>${title}</h3>
    <p class="form-desc">请根据<strong>此刻</strong>的感受作答。1＝完全没有，5＝非常明显。</p>
    <div class="stai-list"></div>
    <div class="row" style="margin-top:14px;justify-content:flex-end">
      <span class="hint-score" style="color:var(--muted);font-size:12px;margin-right:auto"></span>
    </div>
  `;
  const list = wrap.querySelector('.stai-list');
  const scoreEl = wrap.querySelector('.hint-score');

  for (const item of STAI_ITEMS) {
    const row = document.createElement('div');
    row.className = 'stai-item';
    row.innerHTML = `<p class="stai-q">${item.id}. ${item.text}</p>`;
    const scale = document.createElement('div');
    scale.className = 'stai-scale';
    scale.setAttribute('role', 'radiogroup');
    scale.setAttribute('aria-label', item.text);
    for (const opt of LIKERT_LABELS) {
      const lab = document.createElement('label');
      lab.innerHTML = `<input type="radio" name="stai_${item.id}" value="${opt.value}" /><span>${opt.value}</span><span>${opt.label}</span>`;
      scale.appendChild(lab);
    }
    row.appendChild(scale);
    list.appendChild(row);
  }

  const getAnswers = () => {
    const answers = {};
    for (const item of STAI_ITEMS) {
      const checked = wrap.querySelector(`input[name="stai_${item.id}"]:checked`);
      if (checked) answers[item.id] = Number(checked.value);
    }
    return answers;
  };

  const refresh = () => {
    const scored = scoreSTAI(getAnswers());
    scoreEl.textContent = scored.complete ? `已完成 · 总分 ${scored.total}` : '请完成全部 6 题';
    onChange?.(scored);
  };

  wrap.addEventListener('change', refresh);
  container.appendChild(wrap);
  refresh();

  return {
    getAnswers,
    getScore: () => scoreSTAI(getAnswers()),
    isComplete: () => scoreSTAI(getAnswers()).complete,
    destroy: () => { wrap.remove(); },
    el: wrap,
  };
}
