import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { setVoicePlaybackState, type VoicePlaybackState } from '@/store/voice-playback'

import type { VoiceActivityState } from './types'
import { VoiceActivity, VoicePlaybackActivity } from './voice-activity'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

function pane(state: VoiceActivityState) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <VoiceActivity state={state} />
    </I18nProvider>
  )
}

describe('VoiceActivity accessibility', () => {
  it('keeps the dictation timer visible without announcing every tick', () => {
    render(pane({ elapsedSeconds: 65, levelStore: atom(0.5), status: 'recording' }))

    const status = screen.getByRole('status')
    const timer = screen.getByText('1:05')

    expect(status.getAttribute('aria-live')).toBe('polite')
    expect(status.textContent).toContain('Dictating')
    expect(status.textContent).toContain('1:05')
    expect(timer.getAttribute('aria-hidden')).toBe('true')
  })
})

describe('VoiceActivity live transcript (stt.streaming)', () => {
  const SHORT = 'so the plan for tomorrow'

  const LONG =
    'so the plan for tomorrow is to pick up the parcel before lunch, call the landlord about the heater, ' +
    'then finish the cover letter and send it before five'

  // jsdom has no layout: give every box more content than it shows, the way
  // the pane looks once speech outgrows it.
  const SCROLL_HEIGHT = 240

  const dictating = (partial: string): VoiceActivityState => ({
    elapsedSeconds: 12,
    levelStore: atom(0.4),
    partial,
    status: 'recording'
  })

  /** Whether the element holding the text, or a box around it, is scrolled to its end. */
  function scrolledToEnd(text: HTMLElement) {
    for (let el: HTMLElement | null = text; el; el = el.parentElement) {
      if (el.scrollTop > 0 && el.scrollTop >= el.scrollHeight - el.clientHeight) {
        return true
      }
    }

    return false
  }

  function speak() {
    vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(SCROLL_HEIGHT)
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(60)
    const view = render(pane(dictating(SHORT)))
    view.rerender(pane(dictating(LONG)))

    return screen.getByText(LONG)
  }

  it('keeps the newest recognised words in view as speech outgrows the pane', () => {
    expect(scrolledToEnd(speak())).toBe(true)
  })

  it('announces the dictation state, not the whole transcript on every update', () => {
    const transcript = speak()

    expect(screen.getByRole('status').textContent).toContain('Dictating')
    expect(transcript.closest('[aria-live]')?.getAttribute('aria-live')).toBe('off')
  })
})

function renderPlaybackBox(sessionId: string | null) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <VoicePlaybackActivity sessionId={sessionId} />
    </I18nProvider>
  )
}

function speaking(sessionId: string | null): VoicePlaybackState {
  return {
    audioElement: null,
    messageId: 'msg-1',
    sessionId,
    sequence: 1,
    source: 'read-aloud',
    status: 'speaking'
  }
}

// The playback box must scope to the session that started playback. Before
// this, the global store carried no session id, so the box lit up above EVERY
// open session's composer while a single answer played.
describe('VoicePlaybackActivity — session scoping', () => {
  afterEach(() => {
    cleanup()
    setVoicePlaybackState({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  })

  it('renders the box for the session that started playback', () => {
    setVoicePlaybackState(speaking('session-A'))
    renderPlaybackBox('session-A')
    expect(screen.getByRole('status')).toBeTruthy()
  })

  it('does NOT render the box in other open sessions', () => {
    setVoicePlaybackState(speaking('session-A'))
    renderPlaybackBox('session-B')
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('renders nothing when playback is idle', () => {
    setVoicePlaybackState({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
    const { container } = renderPlaybackBox('session-A')
    expect(container.firstChild).toBeNull()
  })
})
