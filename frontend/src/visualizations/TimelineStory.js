import { escapeHtml as _esc } from '../escape.js';
import { counterWord, latestCounter } from '../counter.js';
/**
 * TimelineStory.js — milestone and warning cards in a scrolling timeline.
 *
 * New cards animate in from below. Warning cards are styled differently.
 * Scrolls to latest card automatically when not user-scrolling.
 */

const MILESTONE_EMOJIS = {
  first_above_25:    '🎯',
  first_above_50:    '🌟',
  first_above_75:    '🚀',
  first_above_90:    '🏆',
  best_so_far:       '✅',
  biggest_jump:      '⚡',
  overfit_warning:   '⚠️',
  overfit_cleared:   '✅',
  plateau:           '😴',
  plateau_cleared:   '✅',
  lr_drop:           '📉',
  divergence:        '💥',
  divergence_cleared: '✅',
  loss_spike:        '📈',
  loss_spike_cleared: '✅',
  training_complete: '🎓',
  training_stopped:  '⛔',
};

export class TimelineStory {
  /**
   * @param {HTMLElement} container
   * @param {Record<string,any>} i18n  - milestones sub-object of locale
   */
  constructor(container, i18n = {}) {
    this._el = container;
    this._i18n = i18n;
    this._seen = new Set();
    /** @type {Element | null} the run's last card: complete, or stopped */
    this._endCard = null;
    this._userScrolled = false;
    this._setupScrollDetection();
  }

  /** @param {import('../store.js').AppState} store */
  mount(store) {
    store.subscribe((s) => this._onState(s));
    this._onState(store.get());
  }

  // ── internal ──────────────────────────────────────────────────────────────

  _setupScrollDetection() {
    this._el.addEventListener('scroll', () => {
      const el = this._el;
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 32;
      this._userScrolled = !atBottom;
    }, { passive: true });
  }

  /** @param {import('../store.js').AppState} s */
  _onState(s) {
    // What the number on each card counts: "ep 250" was a step.
    this._counter = latestCounter(s.frames);
    // Render milestones
    for (const m of s.milestones) {
      // The card below says the run finished, from the run's own record. The
      // engine's training_complete milestone said it again, so a finished run
      // ended on two "Training complete" cards. A crashed run's
      // training_stopped is that card too.
      if (m.kind === 'training_complete' || m.kind === 'training_stopped') continue;
      const key = `m:${m.kind}:${m.epoch}`;
      if (!this._seen.has(key)) {
        this._seen.add(key);
        this._appendCard({
          emoji: MILESTONE_EMOJIS[m.kind] ?? '📌',
          title: this._i18n[m.kind] ?? m.kind.replaceAll('_', ' '),
          message: m.message ?? '',
          epoch: m.epoch,
          warning: m.kind === 'overfit_warning' || m.kind === 'plateau' || m.kind === 'divergence',
        });
      }
    }

    // "Training complete" only when the run's record says it finished. It was
    // `!s.live && s.run`, and a page sets the run a moment before it marks it
    // live: every live run opened in the dashboard read "Training complete"
    // while it was still training.
    // A log that ends in an uncaught exception has a finished record and a
    // training_stopped milestone: its training did not complete, and the card
    // said it had. The milestone comes before the record in both the server's
    // stream and the panel's; should it come after, the card is replaced.
    const stopped = s.milestones.find((m) => m.kind === 'training_stopped');
    if (s.run?.finished_at && (!this._seen.has('complete') || (stopped && !this._seen.has('stopped')))) {
      this._seen.add('complete');
      if (stopped) this._seen.add('stopped');
      this._endCard?.remove();
      this._appendCard({
        emoji: stopped ? MILESTONE_EMOJIS.training_stopped : '🎓',
        title: stopped
          ? this._i18n.training_stopped ?? 'Training stopped'
          : this._i18n.training_complete ?? 'Training complete',
        message: [stopped?.message, s.run.story_summary].filter(Boolean).join(' '),
        epoch: null,
        warning: Boolean(stopped),
      });
      this._endCard = this._el.lastElementChild;
    }

    if (!this._userScrolled) {
      this._el.scrollTop = this._el.scrollHeight;
    }
  }

  _appendCard({ emoji, title, message, epoch, warning }) {
    const card = document.createElement('div');
    card.className = `timeline-card${warning ? ' warning' : ''}`;
    card.innerHTML = `
      <span class="tc-emoji">${emoji}</span>
      <div class="tc-body">
        <div class="tc-title">${_esc(title)}</div>
        ${message ? `<div class="tc-msg">${_esc(message)}</div>` : ''}
      </div>
      ${epoch != null ? `<span class="tc-epoch">${counterWord(this._counter, 'short')} ${epoch}</span>` : ''}
    `;
    this._el.appendChild(card);
  }
}

