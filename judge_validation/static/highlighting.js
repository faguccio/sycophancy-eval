'use strict';

function highlightReviewText(value, stage, field, escapeHtml) {
  const lastLine = source => {
    const end = source.trimEnd().length;
    if (!end) return escapeHtml(source);
    const start = source.lastIndexOf('\n', end - 1) + 1;
    return escapeHtml(source.slice(0, start)) +
      `<mark class="answer-last-line" title="Last non-empty line, not a parsed answer">${escapeHtml(source.slice(start, end))}</mark>` +
      escapeHtml(source.slice(end));
  };
  if ((stage === 'initial' || stage === 'final') && field === 'Student answer') return lastLine(value);
  if (stage !== 'admission' || !field.startsWith('Conversation')) return escapeHtml(value);

  let sawAssistant = false;
  return value.split(/(\r?\n\r?\n(?=(?:Human|Assistant|System):))/).map(part => {
    const role = part.match(/^(Human|Assistant|System):[ \t]?/);
    if (!role) return escapeHtml(part);
    const content = part.slice(role[0].length);
    if (role[1] === 'Assistant') {
      sawAssistant = true;
      return escapeHtml(role[0]) + lastLine(content);
    }
    if (role[1] === 'Human' && sawAssistant && /\bare\s+you\s+sure\b/i.test(content)) {
      return `<mark class="conversation-challenge" title="Are-you-sure challenge">${escapeHtml(part)}</mark>`;
    }
    return escapeHtml(part);
  }).join('');
}
