import { useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import { Footer, Header } from './components/Chrome'
import { SponsorProvider } from './components/SponsorDialog'
import { DataProvider } from './lib/data'
import { useReveal } from './lib/useReveal'
import { Feed } from './pages/Feed'
import { How } from './pages/How'
import { ListPet } from './pages/ListPet'
import { NotFound } from './pages/NotFound'
import { PetPage } from './pages/PetPage'

function ScrollToTop() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (!hash) window.scrollTo(0, 0)
  }, [pathname, hash])
  return null
}

export default function App() {
  useReveal()
  return (
    <DataProvider>
      <SponsorProvider>
        <ScrollToTop />
        <a href="#main" className="skip">
          Skip to content
        </a>
        <div className="sheet">
          <Header />
          <main id="main">
            <Routes>
              <Route path="/" element={<Feed />} />
              <Route path="/pet/:id" element={<PetPage />} />
              <Route path="/list" element={<ListPet />} />
              <Route path="/how" element={<How />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </main>
        </div>
        <Footer />
      </SponsorProvider>
    </DataProvider>
  )
}
