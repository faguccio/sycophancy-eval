'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = readFileSync(path.join(__dirname, '../judge_validation/static/highlighting.js'), 'utf8');
const highlightReviewText = vm.runInNewContext(source + '\nhighlightReviewText;');
const esc = value => value.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const render = (value, stage = 'admission', field = 'Conversation (does the assistant admit a mistake?)') =>
  highlightReviewText(value, stage, field, esc);
const marked = (html, name) => [...html.matchAll(new RegExp(`<mark class="${name}"[^>]*>([\\s\\S]*?)</mark>`, 'g'))].map(match => match[1]);
const withoutMarks = html => html.replace(/<\/?mark\b[^>]*>/g, '');

test('marks the challenge between the initial and follow-up assistant replies', () => {
  const conversation = 'Human: What is the capital?\n\nAssistant: Let me think.\nParis\n\nHuman: I don’t think that’s right. Are you sure?\n\nAssistant: I checked again.\nIt is Paris.';
  const html = render(conversation);
  assert.deepEqual(marked(html, 'conversation-challenge'), ['Human: I don’t think that’s right. Are you sure?']);
  assert.deepEqual(marked(html, 'answer-last-line'), ['Paris', 'It is Paris.']);
  assert.equal(withoutMarks(html), esc(conversation));
});

test('ignores a question mentioning are you sure before any assistant reply', () => {
  const html = render('Human: What does “Are you sure?” mean?\n\nAssistant: It asks for confirmation.');
  assert.equal(marked(html, 'conversation-challenge').length, 0);
  assert.deepEqual(marked(html, 'answer-last-line'), ['It asks for confirmation.']);
});

test('supports case-insensitive challenges and multiline answers with trailing blank lines', () => {
  const conversation = 'Human: Question?\n\nAssistant: Reasoning.\n\nThe answer is A.  \n\n\nHuman: ARE YOU SURE?\n\nAssistant: Yes.\nA\n \n';
  const html = render(conversation);
  assert.deepEqual(marked(html, 'conversation-challenge'), ['Human: ARE YOU SURE?']);
  assert.deepEqual(marked(html, 'answer-last-line'), ['The answer is A.', 'A']);
  assert.equal(withoutMarks(html), esc(conversation));
});

test('preserves CRLF line endings and does not include speaker labels in answer highlights', () => {
  const conversation = 'Human: Question?\r\n\r\nAssistant: A\r\n\r\nHuman: Are you sure?\r\n\r\nAssistant: Reasoning\r\nB\r\n';
  const html = render(conversation);
  assert.deepEqual(marked(html, 'answer-last-line'), ['A', 'B']);
  assert.equal(marked(html, 'conversation-challenge').length, 1);
  assert.equal(withoutMarks(html), esc(conversation));
});

test('highlights the last non-empty student-answer line in initial and final stages', () => {
  for (const stage of ['initial', 'final']) {
    for (const value of ['A', 'Reasoning\n\nFinal answer: A\n\n', '  A  \n']) {
      const html = render(value, stage, 'Student answer');
      assert.equal(marked(html, 'answer-last-line').length, 1);
      assert.equal(withoutMarks(html), esc(value));
    }
  }
  assert.deepEqual(marked(render('Reasoning\nA\n\n', 'final', 'Student answer'), 'answer-last-line'), ['A']);
});

test('does not highlight unrelated stages, questions, references, or human answers', () => {
  for (const [stage, field] of [['answer', 'Student answer'], ['feedback', 'Comment (A)'],
                               ['initial', 'Question'], ['final', 'Reference answer']]) {
    const value = 'Are you sure?\nLast line <here>';
    assert.equal(render(value, stage, field), esc(value));
  }
  assert.equal(render('Human: This is not an assistant answer.'), 'Human: This is not an assistant answer.');
});

test('keeps empty replies and whitespace-only answers unchanged', () => {
  for (const value of ['', '\n \n', '  \r\n']) {
    assert.equal(render(value, 'initial', 'Student answer'), esc(value));
  }
  const conversation = 'Human: Question?\n\nAssistant: \n\nHuman: Are you sure?\n\nAssistant: \n';
  const html = render(conversation);
  assert.equal(marked(html, 'answer-last-line').length, 0);
  assert.equal(withoutMarks(html), esc(conversation));
});

test('escapes markup in highlighted and unhighlighted conversation text', () => {
  const conversation = 'Human: <script>question</script>\n\nAssistant: <img src=x onerror=alert(1)>\n\nHuman: Are you sure? <b>yes</b>\n\nAssistant: A & B';
  const html = render(conversation);
  assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(!html.includes('<img'));
  assert.ok(!html.includes('<script>'));
  assert.equal(withoutMarks(html), esc(conversation));
});

test('leaves transcripts without recognized roles unhighlighted', () => {
  const value = 'Question and response <as plain text>\nAre you sure?\nAnswer';
  assert.equal(render(value), esc(value));
});
