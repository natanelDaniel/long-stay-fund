import { useEffect } from 'react'

const SITE = 'Long Stay Fund'

/** Sets the document title; null means the home page. */
export function usePageTitle(title: string | null) {
  useEffect(() => {
    document.title = title ? `${title} · ${SITE}` : `${SITE} · Fund the care of pets waiting longest`
  }, [title])
}
