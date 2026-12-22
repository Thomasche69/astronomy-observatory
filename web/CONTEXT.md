# Findings Webpage (`web/`)

One job: summarize all verified Astronomy Observatory findings — including Paper I (Zenodo DOI `10.5281/zenodo.25516086`), Paper II (`Campaigns 4C–4E` 154-galaxy 30-year radio census), exoplanets, planetary defense, compact objects, and stellar activity — in plain language accessible to non-astronomers, built with React, Tailwind CSS, and 21st.dev components.

## Inputs

- Reference (targets & campaigns): [../targets/_index.md](../targets/_index.md), [../campaigns/CONTEXT.md](../campaigns/CONTEXT.md), [../campaigns/extragalactic_transients/4e_full_mirong_radio_census/CONTEXT.md](../campaigns/extragalactic_transients/4e_full_mirong_radio_census/CONTEXT.md)
- Verified plain-English & technical summary data module: [src/data/findings.ts](src/data/findings.ts)
- Curated diagnostic plates: `public/figures/` (12 plots copied from `targets/` and `campaigns/`, including Paper II Figures 1, 2, and 4)

## 21st.dev Components Used

- `src/components/ui/orbital-hero-section.tsx` — [Orbital Hero Section (@yura)](https://21st.dev/@yura/components/orbital-hero-section)
- `src/components/ui/spotlight.tsx` — [Spotlight (@kevingirelli)](https://21st.dev/@kevingirelli/components/spotlight)
- `src/components/ui/animated-tabs.tsx` — [Animated Tabs (@educalvolpz)](https://21st.dev/@educalvolpz/components/animated-tabs)
- `src/components/ui/number-ticker.tsx` — [Number Ticker (@shadcnspace)](https://21st.dev/@shadcnspace/components/number-ticker-01)

## Process

1. Install dependencies once: `cd web && npm install`
2. Run local dev server: `cd web && npm run dev`
3. Build production bundle: `cd web && npm run build`

## Check

`npm run build` passes TypeScript and Vite bundling cleanly, `21st check` reports clean UI quality, `python3 -I _tools/links.py` reports 0 broken links, and visual inspection confirms readable contrast, plain-English explanations, working figure switchers, technical-verification drawers, track tabs, and full-screen diagnostic chart previews.
