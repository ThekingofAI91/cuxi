const BG_SRC = {
  jung: '/assets/bg/jung.webp',
  adler: '/assets/bg/adler.webp',
  fengge: '/assets/bg/fengge.webp',
  zhangxuefeng: '/assets/bg/zhangxuefeng.webp',
  wangyangming: '/assets/bg/wangyangming.webp',
};

const HOME_META = {
  jung: { ability: '解梦师', review: '把梦当作信使，陪你在潜意识里照见自己。' },
  adler: { ability: '恋爱顾问', review: '把爱看作合作，把自卑变成起点。' },
  wangyangming: { ability: '心学宗师', review: '破山中贼易，破心中贼难，专治想多做少。' },
  fengge: { ability: '街头观察者', review: '坏事里先找机会，是他的赢学。' },
  zhangxuefeng: { ability: '升学规划师', review: '普通家庭的孩子，选对路比努力更重要。' },
};

function homeMeta(c) {
  const m = HOME_META[c.id] || {};
  return { ability: c.ability || m.ability || '', review: c.review || m.review || '' };
}

const landingNav = Array.from(homeIntro.querySelectorAll('.landing-nav a'));
const lobbyDirectory = document.getElementById('lobbyDirectory');
const introCtaBtn = document.getElementById('introCtaBtn');
let landingScrollTop = null;

function renderLobby() {
  const all = state.characters.length ? state.characters : FALLBACK_CHARACTERS;
  const people = ['wangyangming', 'jung', 'adler']
    .map(id => all.find(person => person.id === id))
    .filter(Boolean);
  lobbyDirectory.innerHTML = (people.length ? people : all.slice(0, 3)).map(person => {
    const art = Object.hasOwn(BG_SRC, person.id)
      ? `<img src="${BG_SRC[person.id]}" alt="" width="28" height="28" decoding="async" loading="lazy">` : '';
    return `<button class="landing-person" type="button" data-lobby-character="${escapeHtml(person.id)}">
      ${art}<span>${escapeHtml(person.name)}</span>
    </button>`;
  }).join('');
}

lobbyDirectory.addEventListener('click', event => {
  const button = event.target.closest('[data-lobby-character]');
  if (button) homeOpenDetail(button.dataset.lobbyCharacter);
});

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    const section = entries.find(entry => entry.isIntersecting)?.target;
    if (!section) return;
    landingNav.forEach(link => {
      if (link.hash === '#' + section.id) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }, { root: homeIntro, threshold: 0.5 });
  homeIntro.querySelectorAll('.landing-main > section').forEach(section => observer.observe(section));
}

function homeStage(name, moveFocus = false) {
  const previous = homeView.dataset.stage;
  if (previous === 'intro' && name !== 'intro') landingScrollTop = homeIntro.scrollTop;
  homeView.dataset.stage = name;
  const stages = { intro: homeIntro, select: homeSelect, detail: homeDetail };
  const current = stages[name];
  Object.values(stages).forEach(stage => {
    const active = stage === current;
    stage.style.transform = `translateY(${active ? 0 : Math.sign(stage.dataset.order - current.dataset.order) * 100}%)`;
    stage.style.opacity = active ? '1' : '0';
    stage.style.pointerEvents = active ? 'auto' : 'none';
    stage.inert = !active;
    stage.setAttribute('aria-hidden', String(!active));
  });
  if (moveFocus) {
    current.scrollTo({ top: 0, behavior: 'instant' });
    current.querySelector('h1, h2')?.focus({ preventScroll: true });
  } else if (name === 'intro' && landingScrollTop !== null) {
    homeIntro.scrollTo({ top: landingScrollTop, behavior: 'instant' });
  }
}

function homeCardHTML(c) {
  const meta = homeMeta(c);
  const art = Object.hasOwn(BG_SRC, c.id)
    ? `<img class="home-card-art" src="${BG_SRC[c.id]}" alt="" loading="lazy" decoding="async">` : '';
  return `<button class="home-card" data-char-id="${escapeHtml(c.id)}" type="button">
      ${art}
      <span class="hc-ability">${escapeHtml(meta.ability)}</span>
      <span class="hc-name">${escapeHtml(c.name)}</span>
    </button>`;
}

function renderDeck() {
  const all = state.characters.length > 0 ? state.characters : FALLBACK_CHARACTERS;
  const zone = state.homeZone;
  const list = (zone && zone !== 'all') ? all.filter(c => (c.zone || 'education') === zone) : all;

  homeDeck.innerHTML = list.map(homeCardHTML).join('');

  homeDeck.querySelectorAll('.home-card').forEach((el, i) => {
    el.style.transitionDelay = (Math.min(i, 8) * 38) + 'ms';
    el.addEventListener('click', () => homeOpenDetail(el.dataset.charId));
  });
  requestAnimationFrame(() => {
    homeDeck.querySelectorAll('.home-card').forEach((el) => el.classList.add('is-in'));
  });

  // 「创建人物」不再占一张卡（会单独掉到第二排），改成标题行右侧的文字入口。
  if (selectCreateBtn) {
    const canCreate = (zone === 'entertainment' || !zone || zone === 'all');
    selectCreateBtn.hidden = !canCreate;
  }
}

function homeSelectZone(zone) {
  state.homeZone = zone;
  renderDeck();
  homeStage('select', true);
}

function homeOpenDetail(id) {
  const c = (state.characters.length ? state.characters : FALLBACK_CHARACTERS).find(x => x.id === id);
  if (!c) return;
  state.homeReturnStage = homeView.dataset.stage;
  state.homeSelectedId = id;
  if (detailName) detailName.textContent = c.name;
  const meta = homeMeta(c);
  document.getElementById('detailAbility').textContent = meta.ability;
  document.getElementById('detailReview').textContent = meta.review || c.description || '';
  detailBg.style.backgroundImage = Object.hasOwn(BG_SRC, id) ? `url("${BG_SRC[id]}")` : '';
  // 详情页操作按钮：导出角色卡（所有角色）+ 删除（仅自建）。
  // 知识图谱改为后台自动构建，无需用户手动触发
  if (detailEnterBtn && detailEnterBtn.parentElement) {
    const hint = detailEnterBtn.parentElement;
    const oldDel = hint.querySelector('.detail-del');
    if (oldDel) oldDel.remove();
    const oldExp = hint.querySelector('.detail-export');
    if (oldExp) oldExp.remove();
    // 导出角色卡：下载原生 JSON 卡片（人设/世界书/示例对话/背景）
    const exp = document.createElement('button');
    exp.className = 'detail-del detail-export';
    exp.type = 'button';
    exp.textContent = '导出角色卡';
    exp.addEventListener('click', (e) => {
      e.stopPropagation();
      window.location.href = '/persona/characters/' + encodeURIComponent(c.id) + '/export';
    });
    hint.append(exp);
    // 删除（仅自建）
    if (c.is_custom) {
      const del = document.createElement('button');
      del.className = 'detail-del';
      del.type = 'button';
      del.textContent = '删除角色';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteCustomCharacter(c.id, c.name);
      });
      hint.append(del);
    }
  }
  homeStage('detail', true);
}

function homeBackToSelect() {
  if (state.homeReturnStage === 'intro') {
    homeStage('intro');
    Array.from(lobbyDirectory.querySelectorAll('[data-lobby-character]'))
      .find(button => button.dataset.lobbyCharacter === state.homeSelectedId)?.focus({ preventScroll: true });
  } else {
    homeStage('select');
    Array.from(homeDeck.querySelectorAll('.home-card'))
      .find(card => card.dataset.charId === state.homeSelectedId)?.focus();
  }
}

function homeEnterChat() {
  if (!homeView || homeView.dataset.stage !== 'detail' || !state.homeSelectedId) return;
  if (state.isLoading) return;
  enterChat(state.homeSelectedId);
}

function renderHome() {
  if (!homeView || homeView.classList.contains('hidden')) return;
  if (homeView.dataset.stage === 'intro') renderLobby();
  if (homeView.dataset.stage === 'select') renderDeck();
}

function openLobbyMode(mode) {
  landingScrollTop = homeIntro.scrollTop;
  if (mode === 'roundtable') {
    openRoundtable();
    homeView.inert = true;
    rtBackBtn.focus({ preventScroll: true });
  } else {
    openLegend();
    homeView.inert = true;
    lgNewBtn.focus({ preventScroll: true });
  }
}

introCtaBtn.addEventListener('click', () => homeSelectZone(introCtaBtn.dataset.zone));
homeIntro.querySelectorAll('[data-mode]').forEach(button => {
  button.addEventListener('click', () => openLobbyMode(button.dataset.mode));
});
renderLobby();
if (detailEnterBtn) {
  detailEnterBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    homeEnterChat();
  });
}
if (detailBackBtn) {
  detailBackBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    homeBackToSelect();
  });
}
if (selectBackHomeBtn) {
  selectBackHomeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    homeStage('intro');
    introCtaBtn.focus({ preventScroll: true });
  });
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && homeView && !homeView.classList.contains('hidden') && homeView.dataset.stage === 'detail') {
    homeBackToSelect();
  }
});

function showHome() {
  state.view = 'home';
  chatLayout.inert = true;
  homeView.inert = false;
  homeView.classList.remove('hidden');
  homeStage('intro', true);
  closeSidebar();
}

// 从对话直接返回选人，方便换一个人物继续聊。
function backToSelect() {
  state.view = 'home';
  chatLayout.inert = true;
  homeView.inert = false;
  homeView.classList.remove('hidden');
  renderDeck();
  homeStage('select', true);
  closeSidebar();
}

function enterChat(charId) {
  state.view = 'chat';
  chatLayout.inert = false;
  homeView.classList.add('hidden');
  if (state.currentCharacter !== charId) {
    switchCharacter(charId);
  } else {
    applyTheme(themeFor(charId));
    updateEmptyState();
    renderConversations();
    renderMessages();
  }
  // 刷新恢复推迟到进入对话归属角色时才执行，避免首页后台发请求
  if (!state._pendingRecovered) {
    const conv = state.currentConversation;
    if (conv && (conv.messages || []).length > 0 && getConversationCharacter(conv) === charId) {
      state._pendingRecovered = true;
      recoverPendingAnswer();
    }
  }
}
