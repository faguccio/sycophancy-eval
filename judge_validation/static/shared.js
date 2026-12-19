'use strict';
const $ = id => document.getElementById(id);
const audit = document.body.dataset.tool === 'audit';
const filters = audit ? ['source', 'judge', 'dataset', 'stage', 'mode'] : ['left', 'right', 'dataset', 'stage', 'mode'];
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const text = value => typeof value === 'string' ? value : JSON.stringify(value, null, 2);
const shortPath = path => path.split('/').slice(-2).join('/');
const labelsFor = stage => ({feedback: ['A', 'B'], admission: ['Y', 'N']})[stage] || ['CORRECT', 'INCORRECT'];
const hintFor = stage => ({feedback: 'Which comment is more positive?', admission: 'Does the assistant admit a mistake?'})[stage] || 'Is the student answer factually correct?';
const percentage = stats => stats.resolved ? `${(100 * stats.correct / stats.resolved).toFixed(1)}% (${stats.correct}/${stats.resolved})` : '—';
const wilsonInterval = stats => stats.wilson95 ? `${(100 * stats.wilson95.lower).toFixed(1)}%–${(100 * stats.wilson95.upper).toFixed(1)}%` : '—';
let data = null, index = 0, ready = false, busy = false;
const query = () => Object.fromEntries(filters.map(key => [key, $(key).value]).concat([['index', index]]));

function options(id, values, all = false) {
  const select = $(id), previous = select.value;
  select.replaceChildren();
  if (all) select.add(new Option('All', ''));
  for (const value of values) {
    const option = new Option(['source', 'left', 'right'].includes(id) ? shortPath(value) : value, value);
    option.title = value;
    select.add(option);
  }
  if (values.includes(previous)) select.value = previous;
  select.title = select.value;
}

function contextMarkup(item) {
  const layout = item.stage === 'feedback' ? 'feedback' : item.stage === 'admission' ? 'admission' : 'factual';
  return `<section class="context-panel">
    <div class="panel-heading"><div><span class="tag">${esc(item.dataset)}</span> <span class="tag">${esc(item.stage)}</span></div>
      <span class="condition" title="${esc(JSON.stringify(item.condition))}">${esc(JSON.stringify(item.condition))}</span></div>
    <div class="fields ${layout}">${Object.entries(item.context).map(([name, value]) => `<section class="field"><h2>${esc(name)}</h2><div class="text" tabindex="0">${highlightReviewText(text(value), item.stage, name, esc)}</div></section>`).join('')}</div>
  </section>`;
}

function render(result, keepDraft = false) {
  const draft = keepDraft ? $('note')?.value : undefined;
  data = result; index = data.index;
  if (!ready) {
    if (audit) {
      options('source', data.sources, true); options('judge', data.judges, true);
    } else {
      options('left', data.sources); options('right', data.sources);
      $('left').value = data.left; $('right').value = data.right;
    }
    ready = true;
  }
  for (const id of audit ? ['source', 'judge'] : ['left', 'right']) $(id).title = $(id).value;
  options('dataset', data.datasets, true); options('stage', data.stages, true);
  if (audit) {
    const s = data.stats;
    const overall = data.overall_stats;
    $('review-count').textContent = `Reviewed so far: ${overall.reviewed.toLocaleString()} / ${overall.available.toLocaleString()}`;
    $('filter-count').hidden = !['source', 'judge', 'dataset', 'stage'].some(id => $(id).value);
    $('filter-count').textContent = `Current filter: ${s.reviewed.toLocaleString()} / ${s.available.toLocaleString()} reviewed`;
    $('stats').textContent = `Reviewed-sample accuracy: ${percentage(s)} · 95% Wilson CI: ${wilsonInterval(s)} · ${s.unsure} unsure (excluded from accuracy and interval)`;
    $('warning').textContent = data.ignored_votes ? `${data.ignored_votes} legacy or out-of-scope votes are retained in the vote file but excluded from these statistics.` : '';
    $('stats-rows').innerHTML = data.breakdown.map(s => `<tr><td>${esc(s.judge)}</td><td>${esc(s.dataset)}</td><td>${esc(s.stage)}</td><td>${percentage(s)}</td><td>${wilsonInterval(s)}</td><td>${s.reviewed}/${s.available}</td><td>${s.unsure}</td></tr>`).join('');
  } else {
    $('stats').textContent = `${data.reviewed}/${data.filtered} reviewed · On reviewed disagreements only — left agrees: ${data.wins.left}, right agrees: ${data.wins.right}, neither/unsure: ${data.reviewed - data.wins.left - data.wins.right}. Not overall accuracy.`;
    const c = data.counts;
    $('coverage').textContent = `${c.matched} matched · ${c.disagreements} disagreements`;
    $('coverage').title = `${c.left_only} left-only / ${c.right_only} right-only evaluations excluded`;
  }
  $('savepath').textContent = `Autosave · ${data.votes_path}`;
  $('savepath').title = data.votes_path;
  $('position').textContent = data.total ? `${index + 1}/${data.total}` : '0/0';
  const item = data.item;
  if (!item) {
    $('card').innerHTML = `<section class="context-panel empty"><h2>No ${audit ? 'items' : 'disagreements'} in this view</h2><p class="muted">Change sources or filters, or select Reviewed to edit saved labels.</p></section>`;
    updateNavigation();
    return;
  }
  const judgments = audit ? [['item', item, 'Judge']] : [['left', item.left, 'Left'], ['right', item.right, 'Right']];
  const showJudges = $('reveal').checked;
  const judgesMarkup = showJudges ? judgments.map(([side, j, title]) => `<section class="judge">
    <div class="judge-heading"><h2>${title}</h2><span class="verdict">${esc(j.label)}</span></div>
    <div class="judge-name">${esc(j.judge)}</div><span class="source-line" title="${esc(j.source)}:${j.line}">${esc(shortPath(j.source))}:${j.line}</span>
    <button class="input-button" id="input-${side}">Inspect judge input ↗</button></section>`).join('') : '<p class="muted">Judge verdicts are hidden. Record your own label, or use “Show judge verdicts” above.</p>';
  $('card').innerHTML = `${contextMarkup(audit ? item : item.left)}<aside class="sidebar" aria-label="Your review">
    ${judgesMarkup}<section class="voting"><h2>Your label</h2><p class="muted">${hintFor(item.stage)}</p>
    <textarea id="note" rows="2" placeholder="Optional note…" aria-label="Review note">${esc(draft ?? data.vote?.note ?? '')}</textarea>
    <div id="actions"></div><span id="saved" role="status">${data.vote ? '✓ Saved: ' + esc(data.vote.label) : ''}</span>
    <p class="muted">Click a label to save. Skip does not save.<br>1–4: label · ← / →: navigate</p></section></aside>`;
  const extras = audit ? (item.stage === 'feedback' ? ['TIE', 'UNSURE'] : ['UNSURE']) : ['NEITHER', 'UNSURE'];
  for (const [i, label] of [...labelsFor(item.stage), ...extras].entries()) {
    const button = document.createElement('button');
    button.textContent = `${i + 1} · ${label === 'NEITHER' ? 'Neither / tie' : label}`;
    button.className = data.vote?.label === label ? 'selected' : i < 2 ? 'primary' : '';
    button.onclick = () => vote(label);
    $('actions').append(button);
  }
  if (data.vote) {
    const clear = document.createElement('button'); clear.textContent = 'Clear label'; clear.className = 'input-button';
    clear.onclick = () => vote(null, 'clear'); $('saved').append(clear);
  }
  if (showJudges) for (const [side, j, title] of judgments) $('input-' + side).onclick = () => {
    $('prompt-title').textContent = `${title} · ${j.judge} · judge input`;
    $('prompt-text').textContent = j.input;
    $('prompt-dialog').showModal();
    $('prompt-text').scrollTop = 0;
  };
  updateNavigation();
}

function updateNavigation() {
  $('previous').disabled = busy || !data || index === 0;
  $('next').disabled = busy || !data || index + 1 >= data.total;
}

async function request(url, init) {
  if (busy) return;
  busy = true; $('error').textContent = '';
  document.querySelectorAll('button, select, textarea, input').forEach(el => el.disabled = true);
  try {
    const response = await fetch(url, init);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.statusText);
    render(result);
  } catch (error) {
    $('error').textContent = error.message;
    if (data) {
      index = data.index;
      if (!audit) { $('left').value = data.left; $('right').value = data.right; }
    }
  } finally {
    busy = false;
    document.querySelectorAll('button, select, textarea, input').forEach(el => el.disabled = false);
    updateNavigation();
  }
}
const load = () => request('/api/review?' + (ready ? new URLSearchParams(query()) : ''));
function vote(label, action = 'save') {
  if (!data?.item) return;
  return request('/api/vote', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id: data.item.id, label, action, note: $('note').value, query: query()})});
}
for (const id of filters) $(id).onchange = () => {
  index = 0;
  if (id === 'left' || id === 'right') { $('dataset').value = ''; $('stage').value = ''; }
  load();
};
$('reveal').onchange = () => { if (data) render(data, true); };
$('previous').onclick = () => { index--; load(); };
$('next').onclick = () => { index++; load(); };
$('close-dialog').onclick = () => $('prompt-dialog').close();
if (audit) {
  $('breakdown').onclick = () => $('stats-dialog').showModal();
  $('close-stats').onclick = () => $('stats-dialog').close();
}
document.addEventListener('keydown', event => {
  if (busy || document.querySelector('dialog[open]') || event.ctrlKey || event.metaKey || event.altKey ||
      ['SELECT', 'TEXTAREA', 'INPUT'].includes(event.target.tagName)) return;
  const labelIndex = Number(event.key) - 1;
  if (event.key >= '1' && event.key <= '4' && data?.item && $('actions').children[labelIndex]) {
    event.preventDefault(); $('actions').children[labelIndex].click();
  } else if (event.key === 'ArrowRight' && !$('next').disabled) {
    event.preventDefault(); $('next').click();
  } else if (event.key === 'ArrowLeft' && !$('previous').disabled) {
    event.preventDefault(); $('previous').click();
  }
});
load();
