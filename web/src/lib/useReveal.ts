import { useEffect } from 'react'

/**
 * Entrance for page parts: any element with the class "rv" rises in once its top comes into view.
 * Content is visible by default; it is only held back after this script has run (html.rv-on),
 * and never when the visitor asks for reduced motion. Elements scrolled past (a jump to an anchor)
 * are shown at once, so nothing can stay hidden.
 */
export function useReveal() {
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const root = document.documentElement
    const pending = new Set<Element>()
    let frame = 0

    const check = () => {
      frame = 0
      const limit = window.innerHeight * 0.94
      for (const el of pending) {
        if (!el.isConnected) {
          pending.delete(el)
          continue
        }
        if (el.getBoundingClientRect().top < limit) {
          el.classList.add('in')
          pending.delete(el)
        }
      }
    }
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(check)
    }
    const scan = () => {
      document.querySelectorAll('.rv:not(.in)').forEach((el) => pending.add(el))
      // Wait one painted frame so new elements start from their hidden state and the entrance plays.
      requestAnimationFrame(schedule)
    }

    root.classList.add('rv-on')
    scan()
    const mo = new MutationObserver(scan)
    mo.observe(document.body, { childList: true, subtree: true })
    window.addEventListener('scroll', schedule, { passive: true })
    window.addEventListener('resize', schedule)
    return () => {
      mo.disconnect()
      window.removeEventListener('scroll', schedule)
      window.removeEventListener('resize', schedule)
      if (frame) cancelAnimationFrame(frame)
      root.classList.remove('rv-on')
    }
  }, [])
}
