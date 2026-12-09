const BG_SRC = {
  jung: '/assets/rooms/jung.webp',
  adler: '/assets/rooms/adler.webp',
  fengge: '/assets/bg/fengge.webp',
  zhangxuefeng: '/assets/bg/zhangxuefeng.webp',
  wangyangming: '/assets/rooms/wangyangming.webp',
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
const introCtaBtn = document.getElementById('introCtaBtn');
const castPreview = document.getElementById('castPreview');
const castPreviewArt = document.getElementById('castPreviewArt');
const castPreviewName = document.getElementById('castPreviewName');
const castPreviewAbility = document.getElementById('castPreviewAbility');
const castPreviewReview = document.getElementById('castPreviewReview');
const castEmpty = document.getElementById('castEmpty');
let landingScrollTop = null;
let previewedCharacter = null;
let castCharacters = [];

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
    ? `<img class="home-card-art" src="${BG_SRC[c.id]}" alt="" loading="lazy" decoding="async">`
    : `<span class="home-card-art cast-monogram" aria-hidden="true">${escapeHtml(nameMark(c.name))}</span>`;
  return `<button class="home-card" data-char-id="${escapeHtml(c.id)}" type="button" aria-pressed="false" tabindex="-1">
      <span class="cast-thumb">${art}</span>
      <span class="cast-card-text">
        <span class="hc-name">${escapeHtml(c.name)}</span>
        <span class="hc-ability">${escapeHtml(meta.ability)}</span>
      </span>
    </button>`;
}

function previewCharacter(character) {
  previewedCharacter = character || null;
  castPreview.hidden = !character;
  castEmpty.hidden = Boolean(character);
  if (!character) return;

  const meta = homeMeta(character);
  const art = Object.hasOwn(BG_SRC, character.id) ? BG_SRC[character.id] : '/assets/landing/waterside.webp';
  if (castPreviewArt.getAttribute('src') !== art) castPreviewArt.src = art;
  castPreview.dataset.character = character.id;
  castPreviewName.textContent = character.name;
  castPreviewAbility.textContent = meta.ability;
  castPreviewReview.textContent = meta.review || character.description || '';

  for (const card of homeDeck.querySelectorAll('.home-card')) {
    const selected = card.dataset.charId === character.id;
    card.setAttribute('aria-pressed', String(selected));
    card.tabIndex = selected ? 0 : -1;
  }
}

function renderDeck() {
  const all = state.characters.length > 0 ? state.characters : FALLBACK_CHARACTERS;
  const zone = state.homeZone;
  castCharacters = (zone && zone !== 'all') ? all.filter(c => (c.zone || 'education') === zone) : all;
  const hadFocus = homeDeck.contains(document.activeElement);
  const preferredId = previewedCharacter?.id || state.currentCharacter;
  homeDeck.innerHTML = castCharacters.map(homeCardHTML).join('');
  previewCharacter(castCharacters.find(c => c.id === preferredId) || castCharacters[0]);
  const selected = homeDeck.querySelector('[aria-pressed="true"]');
  if (hadFocus) {
    selected?.focus();
  } else if (selected) {
    const tray = homeDeck.getBoundingClientRect();
    const card = selected.getBoundingClientRect();
    homeDeck.scrollBy({
      top: Math.min(0, card.top - tray.top) + Math.max(0, card.bottom - tray.bottom),
      left: Math.min(0, card.left - tray.left) + Math.max(0, card.right - tray.right),
      behavior: 'instant',
    });
  }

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
    introCtaBtn.focus({ preventScroll: true });
  } else {
    homeStage('select');
    Array.from(homeDeck.querySelectorAll('.home-card'))
      .find(card => card.dataset.charId === state.homeSelectedId)?.focus();
  }
}

function homeEnterChat() {
  if (!homeView || homeView.dataset.stage !== 'detail' || !state.homeSelectedId) return;
  enterChat(state.homeSelectedId);
}

function renderHome() {
  if (!homeView || homeView.classList.contains('hidden')) return;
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
homeDeck.addEventListener('click', event => {
  const button = event.target.closest('.home-card');
  if (button) previewCharacter(castCharacters.find(c => c.id === button.dataset.charId));
});
homeDeck.addEventListener('keydown', event => {
  const card = event.target.closest('.home-card');
  if (!card) return;
  const index = castCharacters.findIndex(c => c.id === card.dataset.charId);
  const last = castCharacters.length - 1;
  const positions = {
    ArrowUp: Math.max(index - 1, 0),
    ArrowLeft: Math.max(index - 1, 0),
    ArrowDown: Math.min(index + 1, last),
    ArrowRight: Math.min(index + 1, last),
    Home: 0,
    End: last,
  };
  if (!Object.hasOwn(positions, event.key)) return;
  event.preventDefault();
  const next = positions[event.key];
  previewCharacter(castCharacters[next]);
  homeDeck.children[next]?.focus();
});
document.getElementById('castStartBtn').addEventListener('click', () => {
  if (previewedCharacter) enterChat(previewedCharacter.id);
});
document.getElementById('castDetailsBtn').addEventListener('click', () => {
  if (previewedCharacter) homeOpenDetail(previewedCharacter.id);
});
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
  previewedCharacter = null;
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
  const conv = state.currentConversation;
  if (conv && getConversationCharacter(conv) === charId) {
    recoverPendingAnswer(conv);
  }
}
