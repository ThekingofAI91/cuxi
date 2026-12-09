// ============================================================
// 消息渲染
// ============================================================
// 处理进度文案：节点名是实现细节（retrieval_agent 这种），不该直接甩给用户看。
// 统一映射成"正在做什么"，新增节点记得在这里补一条。
const AGENT_STEP_LABELS = {
  chat_agent: '判断该怎么回应',
  supervisor: '判断该怎么回应', // 2026-11-17 改名前的旧值，历史会话的 route_history 仍在用
  tool_agent: '斟酌要不要查资料',
  retrieval_agent: '翻查原著',
  analysis_agent: '组织回答',
  verifier: '核对引用',
};

// 酒馆式开场白气泡：角色先开口，进对话即见。
// 这是角色卡里写死的一句话，不走 LLM、不入库、不进入对话历史，纯粹消除"空白页"的出戏感。
function openingBubbleHTML(text) {
  const character = currentChar();
  const name = character?.name || '对话';
  const hasPrint = ['jung', 'wangyangming', 'adler', 'fengge', 'zhangxuefeng'].includes(character?.id);
  return `
    <section class="chat-opening msg-animate" aria-labelledby="chatOpeningName">
      <div class="chat-opening-copy">
        <h1 id="chatOpeningName">${escapeHtml(name)}</h1>
        <div class="chat-opening-quote md-body">${renderMarkdownLite(text)}</div>
      </div>
      ${hasPrint ? '<div class="chat-opening-print" aria-hidden="true"></div>' : ''}
    </section>`;
}

function renderMessages() {
  const request = activeChatRequest();
  updateChatControls();
  emptyState.style.display = 'none';
  const msgs = state.currentConversation?.messages || [];
  updateEmptyLayout();
  if (msgs.length === 0) {
    emptyState.style.display = 'flex';
    chatScroll.innerHTML = '';
    const opening = currentChar()?.first_mes || '';
    if (opening) chatScroll.innerHTML = openingBubbleHTML(opening);
    chatScroll.appendChild(emptyState);
    return;
  }

  // 定位最后一条助手消息：操作条（重答/朗读）只出现在最新回答上
  let lastAssistantIdx = -1;
  for (let i = msgs.length - 1; i >= 0; i--) {
    if (msgs[i].type === 'assistant') { lastAssistantIdx = i; break; }
  }

  let html = '';
  for (let i = 0; i < msgs.length; i++) {
    const msg = msgs[i];
    const animClass = (i >= state._animateFromIndex) ? ' msg-animate' : '';

    if (msg.type === 'user') {
      html += `
        <div class="message-group${animClass}">
          <div class="message-row user-row">
            <div class="avatar user">我</div>
            <div class="message-content">
              <div class="user-text">${escapeHtml(msg.content)}<button class="user-edit-btn" type="button" data-edit-idx="${i}" title="编辑这条消息（之后的对话将作废）">✎ 编辑</button></div>
              <div class="message-ts user-ts">${formatTime()}</div>
            </div>
          </div>
        </div>`;
    } else if (msg.type === 'assistant') {
      // 内部代理名（chat / retrieval …）是实现细节，不再展示
      const icon = getAssistantIcon();
      const graphTag = msg.extra?.graph_used
        ? '<span class="agent-badge kg-badge" title="本轮回答由 AI 自主调用知识图谱增强生成">已调用知识图谱</span>' : '';
      const recoveredTag = msg.extra?.recovered
        ? '<span class="recovered-tag">刷新后恢复</span>' : '';
      // 引用出处：本轮注入的资料清单，默认折叠。
      // 判据只看后端有没有发 citations，不再看正文有没有 [n]——模型经常整篇不标角标
      // （纯推理型回答尤其如此），旧判据会让整块出处无声消失，看起来像"知识库没被用"。
      // 寒暄轮走轻量检索、没有资料注入，后端不发 citations，所以不会冒出无关出处。
      const citeText = (msg.extra?.citations || '').trim();
      const citeCount = citeText ? citeText.split('\n').filter((l) => l.trim()).length : 0;
      const citeReport = citeCount
        ? `<details class="cite-report"><summary>引用出处 · 本轮 ${citeCount} 条</summary><div class="cite-report-body">${escapeHtml(citeText)}</div></details>`
        : '';
      // 多版本回答（重新生成产生的候选）：可在版本间来回切换
      const variants = (msg.extra?.variants && msg.extra.variants.length > 1) ? msg.extra.variants : null;
      const vIdx = variants ? Math.min(msg.extra.variantIndex ?? variants.length - 1, variants.length - 1) : 0;
      const variantBar = variants ? `
              <div class="variant-switch">
                <button class="msg-act" type="button" data-variant-idx="${i}" data-variant-dir="-1" ${vIdx <= 0 ? 'disabled' : ''}>‹</button>
                <span>第 ${vIdx + 1}/${variants.length} 版</span>
                <button class="msg-act" type="button" data-variant-idx="${i}" data-variant-dir="1" ${vIdx >= variants.length - 1 ? 'disabled' : ''}>›</button>
              </div>` : '';
      const actions = (i === lastAssistantIdx && !request) ? `
              <div class="msg-actions">
                <button class="msg-act" type="button" data-regen="1" title="换个说法，重新回答这条消息">↻ 重新生成</button>
                <button class="msg-act${state._ttsIdx === i ? ' tts-on' : ''}" type="button" data-tts-idx="${i}" title="朗读这段回答">${state._ttsIdx === i ? '停止' : '朗读'}</button>
              </div>` : '';
      const branchButton = `<button class="msg-act" type="button" data-branch-idx="${i}">从此分支</button>`;
      html += `
        <div class="message-group${animClass}" data-message-index="${i}">
          <div class="message-row">
            <div class="avatar assistant">${icon}</div>
            <div class="message-content">
              <div class="md-body">${renderMarkdownLite(isImmersiveTheme() ? stripMetaSections(msg.content) : msg.content, msg.extra?.doc_map)}</div>
              ${citeReport}
              ${graphTag ? `<div class="agent-badges">${graphTag}</div>` : ''}${recoveredTag}
              ${actions}${variantBar}${branchButton}
              <div class="message-ts"><span class="ai-tag" title="本条内容由人工智能生成（AI-generated content）">AI 生成</span>${formatTime()}</div>
            </div>
          </div>
        </div>`;
    } else if (msg.type === 'system') {
      html += `
        <div class="message-group${animClass}">
          <div class="message-row center-row">
            <span class="sys-chip">${escapeHtml(msg.content)}</span>
          </div>
        </div>`;
    } else if (msg.type === 'error') {
      const retryBtn = msg.extra?.retryQuery
        ? `<button class="err-retry" type="button" data-retry-query="${escapeHtml(msg.extra.retryQuery)}">重试</button>`
        : '';
      html += `
        <div class="message-group${animClass}">
          <div class="message-row center-row">
            <span class="err-chip">${escapeHtml(msg.content)}</span>${retryBtn}
          </div>
        </div>`;
    }
  }

  state._animateFromIndex = msgs.length;

  if (request) {
    const icon = getAssistantIcon();
    html += `
      <div class="message-group" id="thinkingIndicator">
        <div class="message-row">
          <div class="avatar assistant">${icon}</div>
          <div class="message-content">
            <div class="thinking-indicator">
              <span>正在生成回答</span>
              <div class="thinking-dots"><span></span><span></span><span></span></div>
            </div>
            <div class="thinking-sub" id="thinkingSubtext"></div>
          </div>
        </div>
      </div>`;
  }

  chatScroll.innerHTML = html;
  // 失败消息附带"重试"：一键重发刚才的问题（先移除失败轮次，避免消息重复）
  chatScroll.querySelectorAll('.err-retry').forEach(btn => {
    btn.addEventListener('click', () => {
      if (activeChatRequest() || state.currentConversation?.pendingTurn) return;
      const q = btn.dataset.retryQuery;
      if (!q || !state.currentConversation) return;
      const msgs = state.currentConversation.messages;
      for (let i = msgs.length - 1; i >= 0; i--) {
        if (msgs[i].type === 'error' && msgs[i].extra?.retryQuery === q) {
          if (i > 0 && msgs[i - 1].type === 'user' && msgs[i - 1].content === q) msgs.splice(i - 1, 2);
          else msgs.splice(i, 1);
          break;
        }
      }
      sendQuery(q);
    });
  });
  // ---- 新增操作绑定：历史编辑 / 重新生成 / 朗读 / 版本切换 ----
  chatScroll.querySelectorAll('.user-edit-btn').forEach(btn => {
    btn.addEventListener('click', () => editUserMessage(Number(btn.dataset.editIdx)));
  });
  chatScroll.querySelectorAll('[data-regen]').forEach(btn => {
    btn.addEventListener('click', regenerateLast);
  });
  chatScroll.querySelectorAll('[data-tts-idx]').forEach(btn => {
    btn.addEventListener('click', () => ttsToggle(Number(btn.dataset.ttsIdx)));
  });
  chatScroll.querySelectorAll('[data-variant-idx]').forEach(btn => {
    btn.addEventListener('click', () =>
      switchVariant(Number(btn.dataset.variantIdx), Number(btn.dataset.variantDir)));
  });
  chatScroll.querySelectorAll('[data-branch-idx]').forEach(btn => {
    btn.addEventListener('click', () => branchConversation(Number(btn.dataset.branchIdx)));
  });
  chatScroll.querySelectorAll('[data-evidence]').forEach(button => {
    button.addEventListener('click', () => {
      const message = msgs[Number(button.closest('[data-message-index]').dataset.messageIndex)];
      const evidence = message?.extra?.doc_map?.find(entry => String(entry.n) === button.dataset.evidence);
      if (!evidence?.text) return;
      document.getElementById('evidenceTitle').textContent = [
        '[' + evidence.n + ']', evidence.kind === 'infer' ? '图谱推断' : '检索原文',
        evidence.source, evidence.heading,
      ].filter(Boolean).join(' · ');
      document.getElementById('evidenceText').textContent = evidence.text;
      document.getElementById('evidenceDialog').showModal();
    });
  });
  if (request?.text) updateStreamingBubble();
  else if (request?.hint) updateThinkingText(request.hint);
  scrollToBottom();
}

// ============================================================
// SSE 查询
// ============================================================
const chatRequests = new Map();

function activeChatRequest() {
  return chatRequests.get(state.currentConversation?.id);
}

function updateChatControls() {
  const request = activeChatRequest();
  sendBtn.disabled = !!request || !!state.currentConversation?.pendingTurn || !queryInput.value.trim();
  document.getElementById('exportChatBtn').disabled = !chatHistory(state.currentConversation?.messages || []).length;
  const stop = document.getElementById('stopChatBtn');
  sendBtn.hidden = !!request;
  stop.hidden = !request;
  stop.disabled = !request?.started || !!request.stopping;
  const status = request ? '生成中' : state.currentConversation?.pendingTurn ? '正在恢复上一轮' : '';
  setStatus(status ? 'busy' : 'idle', status);
}

function chatHistory(messages) {
  const history = [];
  for (let index = 0; index + 1 < messages.length; index++) {
    const user = messages[index];
    const assistant = messages[index + 1];
    if (user.type === 'user' && assistant.type === 'assistant') {
      history.push({ type: 'user', content: user.content }, { type: 'assistant', content: assistant.content });
      index++;
    }
  }
  return history;
}

function assistantVersion(message) {
  const { variants, variantIndex, ...extra } = message.extra || {};
  return { content: message.content, extra };
}

function answerVersions(message) {
  const versions = message.extra?.variants;
  if (!versions?.length) return [assistantVersion(message)];
  return versions.map((version, index) => typeof version === 'string'
    ? { content: version, extra: index === versions.length - 1 ? assistantVersion(message).extra : {} }
    : version);
}

function writeChatAnswer(conversation, pending, answer, recovered = false) {
  if (!state.conversations.includes(conversation) || conversation.pendingTurn?.turnId !== pending.turnId) return;
  const messages = conversation.messages;
  const version = {
    content: answer.final_answer,
    extra: {
      turn_id: pending.turnId,
      agents: answer.route_history || [],
      graph_used: !!answer.graph_used,
      doc_map: answer.doc_map || [],
      citations: answer.citations || '',
      recovered,
    },
  };
  const index = messages.findIndex(message => message.type === 'user' && message.extra?.turn_id === pending.userTurnId);
  if (index < 0) return;
  const prior = pending.regenerate && messages[index + 1]?.type === 'assistant' ? messages[index + 1] : null;
  if (prior) {
    const versions = [...answerVersions(prior), version];
    messages[index + 1] = {
      type: 'assistant', content: version.content, time: Date.now(),
      extra: { ...version.extra, variants: versions, variantIndex: versions.length - 1 },
    };
  } else if (messages[index + 1]?.type !== 'assistant') {
    messages.splice(index + 1, 0, { type: 'assistant', ...version, time: Date.now() });
  }
  delete conversation.pendingTurn;
  saveState();
}

function failChatTurn(conversation, pending, message, retry = false) {
  if (!state.conversations.includes(conversation) || conversation.pendingTurn?.turnId !== pending.turnId) return;
  delete conversation.pendingTurn;
  conversation.messages.push({
    type: retry ? 'error' : 'system',
    content: message,
    extra: retry && !pending.regenerate ? { retryQuery: pending.query } : {},
    time: Date.now(),
  });
  saveState();
}

async function sendQuery(query, options = {}) {
  if (activeChatRequest() || !query.trim()) return;
  if (!state.currentConversation) newConversation();
  const conversation = state.currentConversation;
  const sessionId = conversation.sessionId || state.sessionId;
  if (!sessionId || conversation.pendingTurn) return;
  conversation.sessionId = sessionId;
  const messages = conversation.messages;
  const turnId = crypto.randomUUID();
  const originalUser = options.user;
  if (originalUser) {
    originalUser.extra ||= {};
    originalUser.extra.turn_id ||= crypto.randomUUID();
  }
  const history = chatHistory(originalUser ? messages.slice(0, messages.indexOf(originalUser)) : messages);
  const pending = {
    turnId, query, regenerate: !!originalUser,
    userTurnId: originalUser?.extra.turn_id || turnId,
  };
  if (!originalUser) {
    messages.push({ type: 'user', content: query, extra: { turn_id: turnId }, time: Date.now() });
    if (messages.length === 1) conversation.title = query.slice(0, 30) + (query.length > 30 ? '…' : '');
  }
  conversation.pendingTurn = pending;
  const request = { conversation, sessionId, turnId, started: false, stopping: false, text: '', hint: '' };
  chatRequests.set(conversation.id, request);
  conversation._draft = '';
  queryInput.value = '';
  autoResize(queryInput);
  saveState();
  renderConversations();
  renderMessages();

  const answer = {};
  let ended = false;
  let definitiveFailure = false;
  try {
    const body = {
      query, session_id: sessionId, character_id: conversation.characterId || state.currentCharacter,
      turn_id: turnId, history, truncate_to_turns: history.length / 2,
      regenerate: pending.regenerate, variant_of: options.variantOf || null,
    };
    const response = await scopedFetch('/persona/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      definitiveFailure = true;
      const data = await response.json().catch(() => ({}));
      throw new Error(data.detail || 'HTTP ' + response.status);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    function onEvent(line) {
      if (!line.startsWith('data: ')) return;
      let event;
      try { event = JSON.parse(line.slice(6)); } catch { return; }
      switch (event.type) {
        case 'start':
          request.started = true;
          if (activeChatRequest() === request) updateChatControls();
          break;
        case 'token':
          request.text += event.content || '';
          if (activeChatRequest() === request) updateStreamingBubble();
          break;
        case 'thinking':
        case 'agent_done':
          request.hint = event.content || '正在' + (AGENT_STEP_LABELS[event.agent] || '处理') + '…';
          if (activeChatRequest() === request) updateThinkingText(request.hint);
          break;
        case 'trace': answer.route_history = event.route_history; break;
        case 'result':
        case 'questions':
          answer.final_answer = event.content;
          answer.graph_used = event.graph_used;
          answer.doc_map = event.doc_map;
          break;
        case 'citations': answer.citations = event.content; break;
        case 'stopped':
          failChatTurn(conversation, pending, '已停止生成。', true);
          break;
        case 'error':
          definitiveFailure = true;
          throw new Error(event.content);
        case 'end': ended = true; break;
      }
    }

    while (true) {
      const { done, value } = await reader.read();
      buffer += value ? decoder.decode(value, { stream: true }) : decoder.decode();
      const parts = buffer.split('\n\n');
      buffer = parts.pop();
      parts.forEach(onEvent);
      if (done) {
        if (buffer.trim()) onEvent(buffer);
        break;
      }
    }
    if (ended && answer.final_answer) writeChatAnswer(conversation, pending, answer);
    else if (ended) failChatTurn(conversation, pending, '本轮未返回回答。', true);
  } catch (error) {
    if (definitiveFailure) failChatTurn(conversation, pending, '查询失败：' + error.message, true);
  } finally {
    chatRequests.delete(conversation.id);
    if (state.currentConversation === conversation) renderMessages();
    if (conversation.pendingTurn?.turnId === turnId) recoverPendingAnswer(conversation);
  }
}

async function stopActiveChat() {
  const request = activeChatRequest();
  if (!request?.started || request.stopping) return;
  request.stopping = true;
  updateChatControls();
  try {
    const path = '/conversation/' + encodeURIComponent(request.sessionId) + '/turns/' + encodeURIComponent(request.turnId) + '/stop';
    const response = await scopedFetch(path, { method: 'POST' });
    if (!response.ok) throw new Error();
  } catch {
    toast('停止失败，请重试');
  } finally {
    request.stopping = false;
    if (activeChatRequest() === request) updateChatControls();
  }
}

function setStatus(mode, text) {
  statusDot.classList.toggle('busy', mode === 'busy');
  // 空闲且无文案时整块隐藏，顶栏只留「反馈」
  if (!text) {
    statusDot.style.display = 'none';
  } else {
    statusDot.style.display = '';
  }
  statusText.textContent = text;
}

// ============================================================
// 对话操作：重新生成 / 编辑历史 / 版本切换 / 朗读
// ============================================================

async function regenerateLast() {
  const conversation = state.currentConversation;
  if (!conversation || activeChatRequest() || conversation.pendingTurn) return;
  const messages = conversation.messages;
  const answerIndex = messages.findLastIndex(message => message.type === 'assistant');
  const user = messages[answerIndex - 1];
  if (answerIndex < 1 || user?.type !== 'user') return;
  if (state._ttsIdx >= answerIndex - 1) stopTTS();
  await sendQuery(user.content, { user, variantOf: messages[answerIndex].extra?.turn_id });
}

// 编辑某条历史消息：该消息及其之后的对话作废，内容放回输入框修改后重发。
// 重发时 sendQuery 会自动携带 truncate_to_turns，后端同步截断存储的历史。
function editUserMessage(idx) {
  if (activeChatRequest() || state.currentConversation?.pendingTurn || !state.currentConversation) return;
  const msgs = state.currentConversation.messages;
  const msg = msgs[idx];
  if (!msg || msg.type !== 'user') return;
  const text = msg.content;
  if (state._ttsIdx >= idx) { stopTTS(); }
  msgs.splice(idx);
  saveState();
  renderConversations();
  renderMessages();
  queryInput.value = text;
  autoResize(queryInput);
  sendBtn.disabled = false;
  queryInput.focus();
}

// 多版本回答切换：把指定版本设为当前内容（历史配对随 msg.content 走）
function switchVariant(idx, dir) {
  if (activeChatRequest() || state.currentConversation?.pendingTurn || !state.currentConversation) return;
  const msg = state.currentConversation.messages[idx];
  const variants = msg?.extra?.variants;
  if (!variants || variants.length < 2) return;
  const cur = msg.extra.variantIndex ?? variants.length - 1;
  const next = cur + dir;
  if (next < 0 || next >= variants.length) return;
  const versions = answerVersions(msg);
  msg.extra = { ...versions[next].extra, variants: versions, variantIndex: next };
  msg.content = versions[next].content;
  saveState();
  renderMessages();
}

// ---- 朗读（浏览器内置语音合成，零后端成本）----
function cleanTextForTTS(text) {
  return (text || '')
    .replace(/```[\s\S]*?```/g, '（代码略）')
    .replace(/\n---[\s\S]*$/, '')          // 引用出处区块不读
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/\*(.+?)\*/g, '$1')
    .replace(/[#>`|]/g, '')
    .replace(/\s*\n\s*/g, ' ')
    .trim();
}

function stopTTS() {
  try { window.speechSynthesis?.cancel(); } catch (e) { /* 忽略 */ }
  state._ttsIdx = -1;
}

function ttsToggle(idx) {
  const synth = window.speechSynthesis;
  if (!synth) return;
  if (state._ttsIdx === idx) { stopTTS(); renderMessages(); return; }
  synth.cancel();
  const msg = state.currentConversation?.messages?.[idx];
  const text = cleanTextForTTS(msg?.content);
  if (!text) return;
  const u = new SpeechSynthesisUtterance(text.slice(0, 1200));
  u.lang = 'zh-CN';
  u.rate = 1.05;
  u.onend = () => {
    if (state._ttsIdx === idx) { state._ttsIdx = -1; renderMessages(); }
  };
  u.onerror = () => {
    if (state._ttsIdx === idx) { state._ttsIdx = -1; renderMessages(); }
  };
  state._ttsIdx = idx;
  renderMessages();
  synth.speak(u);
}

function updateThinkingText(text) {
  const el = document.getElementById('thinkingSubtext');
  if (el) el.textContent = text;
}

function updateStreamingBubble() {
  let bubble = document.getElementById('streamingBubble');
  if (!bubble) {
    const thinking = document.getElementById('thinkingIndicator');
    if (thinking) {
      thinking.outerHTML = `
        <div class="message-group msg-animate" id="streamingBubble">
          <div class="message-row">
            <div class="avatar assistant">${getAssistantIcon()}</div>
            <div class="message-content">
              <div class="md-body streaming-cursor" id="streamingContent"></div>
            </div>
          </div>
        </div>`;
    }
    bubble = document.getElementById('streamingBubble');
  }
  if (bubble) {
    const contentEl = document.getElementById('streamingContent');
    const text = activeChatRequest()?.text || '';
    if (contentEl) contentEl.innerHTML = renderMarkdownLite(isImmersiveTheme() ? stripMetaSections(text) : text);
    scrollToBottom();
  }
}

// ============================================================
// 轻量 Markdown 渲染（流式 + 最终消息通用）
// ============================================================
function isImmersiveTheme() {
  const t = themeFor(state.currentCharacter) || document.body.dataset.theme;
  return t === 'street' || t === 'live';
}

// 沉浸主题：剥离「要点/关键点/来源/引用」等出戏段落
function stripMetaSections(text) {
  if (!text) return text;
  // 仅剔除明确的系统内部标记行（模型不会自然产出这类内容），
  // 绝不删除人物正常回答中的"要点 / 来源 / 引用 / 参考"等段落，避免内容丢失。
  return text.split('\n').filter(line => {
    const t = line.trim();
    return !/^【系统提示】|^【内部】|^（内部：/.test(t);
  }).join('\n');
}

function renderMarkdownLite(text, docMap) {
  if (!text) return '';
  let html = escapeHtml(text);
  // 内联引用角标两套编号，docMap 由后端 result 事件携带、与提示词资料清单一一对应：
  //   [n]  = 原文片段（检索到的真实段落）
  //   [Gk] = 图谱推断（实体关系的推断句，不是原文字句）
  // 两套分开渲染，避免推断角标混进原文序列（旧 bug：[31] 实际指向一条推断）。
  if (Array.isArray(docMap) && docMap.length) {
    html = html.replace(/\[(G?\d+)\]/g, (m, tag) => {
      const d = docMap.find(x => String(x.n) === tag);
      if (!d) return m;
      const isInfer = d.kind === 'infer';
      const tip = [isInfer ? '推断（非原文）' : '', d.source, d.heading].filter(Boolean).join(' · ');
      if (d.text) {
        return `<button type="button" class="cite-mark${isInfer ? ' is-infer' : ''}" data-evidence="${tag}" title="${escapeHtml(tip)}">[${tag}]</button>`;
      }
      return `<sup class="cite-mark${isInfer ? ' is-infer' : ''}" title="${escapeHtml(tip)}">[${tag}]</sup>`;
    });
  }
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/(?:^|&lt;br&gt;)\s*\*([^*&lt;]+)\*/gm, '<span class="action-text">$1</span>');
  html = html.replace(/(?:^|&lt;br&gt;)\s*(\u3010[^\u3011]+\u3011)/g, '<span class="action-text">$1</span>');
  html = html.replace(/(?:^|&lt;br&gt;)\s*(\uff08[^\uff09]+\uff09)/g, '<span class="action-text">$1</span>');
  html = html.replace(/(?:^|&lt;br&gt;)\s*(\([^)]+\))/g, '<span class="action-text">$1</span>');
  html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
  html = html.replace(/\n\n/g, '</p><p>');
  html = html.replace(/\n/g, '<br>');
  html = '<p>' + html + '</p>';
  html = html.replace(/<p>\s*<\/p>/g, '');
  return html;
}

// ============================================================
// 按轮次恢复断线前已保存的回答
// ============================================================
const recoveringChatTurns = new Set();

async function recoverPendingAnswer(conversation = state.currentConversation) {
  if (!conversation?.sessionId || chatRequests.has(conversation.id)) return;
  const last = conversation.messages.at(-1);
  if (!conversation.pendingTurn && last?.type === 'user' && last.extra?.turn_id) {
    conversation.pendingTurn = { turnId: last.extra.turn_id, userTurnId: last.extra.turn_id, query: last.content };
  }
  const pending = conversation.pendingTurn;
  if (!pending || recoveringChatTurns.has(conversation.id)) return;
  recoveringChatTurns.add(conversation.id);
  const path = '/conversation/pending/' + encodeURIComponent(conversation.sessionId)
    + '?turn_id=' + encodeURIComponent(pending.turnId);
  try {
    const deadline = Date.now() + 120000;
    while (Date.now() < deadline && state.conversations.includes(conversation) && conversation.pendingTurn === pending) {
      try {
        const response = await scopedFetch(path);
        if (response.ok) {
          const data = await response.json();
          if (data.final_answer && data.turn_id === pending.turnId) {
            writeChatAnswer(conversation, pending, data, true);
            return;
          }
          if (['stopped', 'failed', 'interrupted'].includes(data.status)) {
            failChatTurn(conversation, pending, data.status === 'stopped' ? '已停止生成。' : '上一轮未完成。', true);
            return;
          }
        } else if (response.status === 404) {
          failChatTurn(conversation, pending, '找不到上一轮生成记录。', true);
          return;
        }
      } catch { /* 短暂断线后继续查询同一轮 */ }
      await new Promise(resolve => setTimeout(resolve, 2000));
    }
    failChatTurn(conversation, pending, '未能恢复上一轮回答。', true);
  } finally {
    recoveringChatTurns.delete(conversation.id);
    if (state.currentConversation === conversation) renderMessages();
  }
}
const noticeModal = document.getElementById('noticeModal');
function openNotice() { noticeModal.hidden = false; }
function closeNotice() { noticeModal.hidden = true; }
document.getElementById('homeNoticeBtn').addEventListener('click', openNotice);
document.getElementById('sideNoticeBtn').addEventListener('click', openNotice);
document.getElementById('noticeCloseBtn').addEventListener('click', closeNotice);
noticeModal.addEventListener('click', (e) => { if (e.target === noticeModal) closeNotice(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeNotice(); });

sendBtn.addEventListener('click', () => sendQuery(queryInput.value));
document.getElementById('stopChatBtn').addEventListener('click', stopActiveChat);

queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendQuery(queryInput.value);
  }
});

queryInput.addEventListener('input', () => {
  autoResize(queryInput);
  updateChatControls();
});

newChatBtn.addEventListener('click', () => { newConversation(); closeSidebar(); });

// 移动端侧栏
const mobileSidebar = window.matchMedia('(max-width: 900px)');
const sidebarMenuButton = document.getElementById('menuBtn');
const sidebarMainArea = document.getElementById('mainArea');

function openSidebar() {
  if (!mobileSidebar.matches) return;
  sidebar.inert = false;
  sidebar.classList.add('open');
  sidebarMask.classList.add('show');
  sidebarMenuButton.setAttribute('aria-expanded', 'true');
  newChatBtn.focus();
  sidebarMainArea.inert = true;
}

function closeSidebar() {
  const restoreFocus = mobileSidebar.matches && sidebar.contains(document.activeElement);
  sidebarMainArea.inert = false;
  sidebar.classList.remove('open');
  sidebarMask.classList.remove('show');
  sidebarMenuButton.setAttribute('aria-expanded', 'false');
  if (restoreFocus) sidebarMenuButton.focus();
  sidebar.inert = mobileSidebar.matches;
}

sidebarMenuButton.setAttribute('aria-controls', sidebar.id);
sidebarMenuButton.addEventListener('click', openSidebar);
sidebarMask.addEventListener('click', closeSidebar);
sidebar.addEventListener('keydown', event => {
  if (event.key === 'Escape' && sidebar.classList.contains('open')) closeSidebar();
});
mobileSidebar.addEventListener('change', closeSidebar);
closeSidebar();
// 历史注记：这里曾有一行 querySelector('.brand').addEventListener——.brand 元素在某次
// 改版中被移除后，null.addEventListener 在脚本加载时抛 TypeError，导致其后所有绑定
// （含返回按钮）从未执行。死绑定已删，勿再引用不存在的 .brand。
// 返回的是「选择对话者」列表，不是首页分区卡：对话是从 select 往下钻的，上一级是 select。
document.getElementById('backHomeBtn').addEventListener('click', backToSelect);
