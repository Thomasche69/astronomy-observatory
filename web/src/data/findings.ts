export interface HeroStat {
  value: number;
  suffix?: string;
  label: string;
  detail: string;
}

export interface BigPicturePillar {
  title: string;
  question: string;
  explanation: string;
  accent: "star" | "ice";
}

export interface DiscoveryFigure {
  label: string;
  src: string;
  alt: string;
  caption: string;
  howToRead: string;
}

export interface FlagshipDiscovery {
  id: string;
  category: string;
  distanceOrContext: string;
  title: string;
  whatWeFound: string;
  whyItMatters: string;
  accent: "star" | "ice";
  metrics: { label: string; value: string }[];
  technicalNotes: string[];
  figures: DiscoveryFigure[];
  publicationLink?: {
    label: string;
    href: string;
  };
  sourcePath: string;
}

export interface TrackFinding {
  title: string;
  metric: string;
  whatWeFound: string;
  whyItMatters: string;
}

export interface ResearchTrack {
  id: string;
  label: string;
  headline: string;
  intro: string;
  findings: TrackFinding[];
  figures?: DiscoveryFigure[];
}

export interface GlossaryTerm {
  term: string;
  plainMeaning: string;
}

export const PAPER_I_DOI_URL = "https://doi.org/10.5281/zenodo.25516086";
export const PAPER_II_DOI_URL = "https://doi.org/10.5281/zenodo.25534371";
export const EXOPLANET_DOI_URL = "https://doi.org/10.5281/zenodo.25535028";
export const DECAM_3F_DOI_URL = "https://doi.org/10.5281/zenodo.25535289";
export const TESS_3E_DOI_URL = "https://doi.org/10.5281/zenodo.25535882";
export const ORCID_URL = "https://orcid.org/0009-0003-6797-0618";
export const GITHUB_REPO_URL = "https://github.com/Thomasche69/astronomy-observatory";

export const ZENODO_PUBLICATIONS = [
  {
    tag: "Paper II · Extragalactic",
    title: "30-year radio census of 154 dust-obscured TDEs & MirONGs",
    summary:
      "6 newly proven VLASS outflows, newborn LINER jet J134849, Seyfert desert, 9/10 DSA test, and 94.1% resolution trap.",
    doiLabel: "10.5281/zenodo.25534371",
    href: PAPER_II_DOI_URL,
    accent: "star" as const,
  },
  {
    tag: "Paper I · Extragalactic",
    title: "12,044 galaxy-year NEOWISE-R obscured nuclear outburst scan",
    summary:
      "Pixel-verified discoveries CGCG 009-041 (8.35σ VLASS fade), SDSS J112306 (14.4σ E+A echo), and ZTF25aajznaa.",
    doiLabel: "10.5281/zenodo.25516086",
    href: PAPER_I_DOI_URL,
    accent: "star" as const,
  },
  {
    tag: "Planetary defense · 3F",
    title: "19 multi-night uncatalogued DECam asteroids & 14-day D25U27",
    summary:
      "GPU shift-and-stack Newtonian orbits, Kirkwood gaps, C/B-type g,r,i colors, and 117 Gaia DR3 MPC/ADES records.",
    doiLabel: "10.5281/zenodo.25535289",
    href: DECAM_3F_DOI_URL,
    accent: "star" as const,
  },
  {
    tag: "Planetary defense · 3E",
    title: "7 first-ever space-based asteroid rotation periods from TESS",
    summary:
      "Continuous 5-day TESS photometry calibrated to 0.36 s on (852) Wladilena plus ALCDEF v2.0 lightcurve files.",
    doiLabel: "10.5281/zenodo.25535882",
    href: TESS_3E_DOI_URL,
    accent: "ice" as const,
  },
  {
    tag: "Exoplanets · Batch 1",
    title: "Inner 2-day sibling candidates in TOI-4296 and TOI-6621",
    summary:
      "RNAAS Research Note, 2-page vetting dossiers, canonical Mandel–Agol MCMC, and 5M-draw TRICERATOPS validation.",
    doiLabel: "10.5281/zenodo.25535028",
    href: EXOPLANET_DOI_URL,
    accent: "ice" as const,
  },
];

const fig = (filename: string) => `${import.meta.env.BASE_URL}figures/${filename}`;

export const HERO_STATS: HeroStat[] = [
  {
    value: 10,
    label: "Black hole radio outflows",
    detail: "6 newly proven across 154 dusty galaxies",
  },
  {
    value: 2,
    label: "Missed exoplanets",
    detail: "Hidden inner worlds around nearby stars",
  },
  {
    value: 19,
    label: "Undiscovered asteroids",
    detail: "Tracked across multiple nights from archival images",
  },
  {
    value: 7,
    label: "New asteroid spin rates",
    detail: "Measured from space for the first time",
  },
];

export const BIG_PICTURE_PILLARS: BigPicturePillar[] = [
  {
    title: "Solving the \"missing black hole meals\" mystery",
    question: "Why don't optical telescopes see most stars shredded by black holes?",
    explanation:
      "Every large galaxy hides a giant black hole at its center. When a stray star wanders too close, gravity tears it apart in a violent flash. Astronomers long puzzled over why visible-light telescopes catch far fewer of these events than physics predicts. Our 154-galaxy infrared and radio census shows many happen behind dense curtains of cosmic dust — invisible to regular cameras, yet glowing in warm infrared heat and delayed radio shockwaves years later.",
    accent: "star",
  },
  {
    title: "Finding planets hiding behind louder siblings",
    question: "How can NASA's planet-hunting telescope miss an entire world?",
    explanation:
      "NASA's TESS mission spots exoplanets by watching a star dim slightly every time a planet crosses in front of it. When a star already hosts a larger outer planet, automated searches often stop early or drown smaller inner dips in noise. By masking the known outer planets and stacking years of archival data with a local neural network, we pulled two hidden inner worlds out of the noise and flagged 15 false alarms masquerading as planets.",
    accent: "ice",
  },
  {
    title: "Pulling invisible objects straight out of noise",
    question: "How do you discover rocks and black holes too dim to photograph?",
    explanation:
      "Sub-kilometer asteroids are millions of times too faint to spot in a single telescope frame, and sleeping black holes emit no light at all. By shifting and stacking dozens of archival photos along predicted orbits on a laptop GPU — and measuring tiny gravitational wobbles in stars mapped by Europe's Gaia satellite — we can uncover unseen solar-system rocks and dark stellar remnants hiding inside public archives.",
    accent: "star",
  },
];

export const FLAGSHIP_DISCOVERIES: FlagshipDiscovery[] = [
  {
    id: "paper2-mirong-census",
    category: "Paper II published",
    distanceOrContext: "154 dust-obscured galaxies (1995–2025)",
    title: "Complete 30-year radio census of dust-cloaked black hole flares",
    whatWeFound:
      "We audited every published dust-obscured galaxy flare on record — 154 galaxies in total — across 30 years of radio maps from the Very Large Array, ASKAP, and LOFAR. We uncovered four brand-new buried black hole shockwaves that stayed completely invisible in 7 years of optical sky surveys and X-ray archives, plus two newly confirmed fading outbursts in weakly active galaxies. Every confirmed radio fireball peaked 1.4 to 7.2 years (typically 4 years) after its infrared flash.",
    whyItMatters:
      "This census solves three debates at once. First, quiet non-active galaxies launched compact radio shockwaves 22% of the time nearby, whereas already-active Seyfert galaxies produced zero out of 39 — strong evidence these flares are one-off shredded stars rather than routine galaxy-core flickering. Second, 9 out of 10 shockwaves obeyed standard particle-acceleration physics, proving our earlier discovery CGCG 009-041 is a genuine 1-in-10 physical outlier. Third, we exposed a 94.1% telescope-zoom illusion where mismatched radio surveys mistake ordinary galaxy disks for exotic shockwaves.",
    accent: "star",
    metrics: [
      { label: "Galaxies audited", value: "154 (100%)" },
      { label: "Newly proven outflows", value: "6 (+1 jet)" },
      { label: "Radio delay clock", value: "4.0 yr median" },
      { label: "Seyfert desert", value: "0/39 vs 22%" },
    ],
    technicalNotes: [
      "Full deduplicated catalog: 137 Jiang+21 MIRONGs + 18 Masterson+24 Gold/Silver WTP TDEs + Track 4B + TDE 2018hyz benchmark (151/151 VLASS targets with >=3 epochs, 115 4-band ASKAP RACS, 46 forced 1995 NVSS, LOFAR LoTSS DR2 144 MHz, 10.5-yr NEOWISE-R, ALeRCE ZTF, and 6 X-ray catalogs).",
      "4 brand-new optically silent, X-ray-quiet, sub-Hills-mass buried TDE radio outflows (10x–50x above quiescent star-formation floor; flat in-tile controls 5%–11% RMS): J155437.26+525526.4 (9.8σ), J132259.94+330121.9 (5.5σ), J114922.02+544151.4 (4.1σ), and J083536.49+493542.7 (3.7σ); plus 2 weak-AGN outflows J113355.93+670107.0 (9.9σ) and J144227.57+555846.3 (4.4σ).",
      "Host dichotomy: Non-Seyfert 10/111 (9.0%) vs Seyfert 0/39 (0.0%), Fisher p = 0.044 (z < 0.07: 8/37 = 21.6% vs 0/11); outflow hosts show larger mid-IR flares (median ΔW2 = 1.35 vs 0.83 mag at z < 0.08, Mann-Whitney p = 0.034). Resolution trap: 16/17 (94.1%) naive steep RACS-VLASS matches are resolved-out star-forming disks.",
      "Published on Zenodo (DOI 10.5281/zenodo.25534371, continuing Paper I 10.5281/zenodo.25516086) as a 13-page manuscript with arXiv source bundle, machine-readable catalogs, and two Astronomer's Telegram drafts.",
    ],
    figures: [
      {
        label: "Population & Seyfert desert",
        src: fig("mirong-census-dichotomy.png"),
        alt: "Three-panel census figure showing the 94.1 percent radio resolution trap, the Seyfert galaxy outflow desert bar chart, and mid-infrared flare size versus distance.",
        caption:
          "Paper II Figure 1: Resolution-trap false alarms, the Seyfert radio-outflow desert, and larger infrared flares in radio-outflow hosts.",
        howToRead:
          "Left: Red points reveal the 94.1% illusion where sharper radio zoom misses wide galaxy disks. Center: Quiet and composite galaxies launch radio outflows while already-active Seyfert galaxies sit at 0%. Right: Gold stars mark radio outflows clustering at the brightest infrared eruptions.",
      },
      {
        label: "All 12 radio curves & shock test",
        src: fig("mirong-radio-outflows.png"),
        alt: "Three-panel atlas of all 12 confirmed VLASS radio variables, their peak luminosity versus years after infrared flare onset, and the shock-physics spectral index comparison.",
        caption:
          "Paper II Figure 2: 8-year radio brightness curves for all 12 confirmed variables, delayed peak timing, and the 9-of-10 shock-physics test.",
        howToRead:
          "Left: Each panel tracks one galaxy's radio brightness from 2017 to 2025 (most fade or rise and fall; top-left J134849 climbs steadily). Center: Radio waves peak 1.4 to 7.2 years after the infrared flash. Right: 9 of 10 galaxies sit inside the blue standard-physics band; only CGCG 009-041 drops sharply below it.",
      },
    ],
    publicationLink: {
      label: "Paper II on Zenodo (DOI)",
      href: PAPER_II_DOI_URL,
    },
    sourcePath:
      "campaigns/extragalactic_transients/4e_full_mirong_radio_census/CONTEXT.md",
  },
  {
    id: "sdss-j134849",
    category: "Urgent radio alert",
    distanceOrContext: "~2.9 billion light-years away",
    title: "Real-time birth of a newborn black hole jet",
    whatWeFound:
      "Inside the distant galaxy SDSS J134849.38+155902.0 sits a colossal black hole weighing roughly 680 million Suns. Following a huge dusty infrared flare between 2016 and 2019, its radio core brightened monotonically by +55% across three Very Large Array snapshots from 2019 to 2024 — while a comparison radio beacon right next door in the exact same image stayed rock-steady to within 1.5%.",
    whyItMatters:
      "A 680-million-Sun black hole is too massive to shred a Sun-like star outside its event horizon — it would swallow the star whole. Even better, its radio \"color\" flipped completely inside-out between 2019 and 2024, the unmistakable fingerprint of a compact, newborn jet of near-light-speed plasma punching outward right now. Catching a giant black hole switching on a fresh jet in real time is extraordinarily rare, so we drafted an urgent alert calling for high-resolution radio telescopes to photograph it before the next survey pass.",
    accent: "star",
    metrics: [
      { label: "Distance", value: "~2.9B light-yrs" },
      { label: "Black hole mass", value: "~680M Suns" },
      { label: "Radio surge", value: "+55% & rising" },
      { label: "Control star drift", value: "1.5% (flat)" },
    ],
    technicalNotes: [
      "Target: SDSS J134849.38+155902.0 (z = 0.18237, d_L = 885 Mpc, log M_BH = 8.83, LINER host, X-ray quiet across 5 catalogs, ΔW2 = 1.11 mag peaking 2019.02).",
      "VLASS 3 GHz monotonic brightening: 5.21 -> 6.58 -> 8.06 mJy/bm (2019-04 to 2024-06; 13.6σ statistical, 5.5σ including 5% epoch systematics; peak log νLν = 40.35 erg/s; 0.73\" nuclear offset).",
      "Same-beam 2–4 GHz spectral index inverted by +5.9σ from optically thin α = -0.60 ± 0.13 (Ep. 1.2) to synchrotron self-absorbed α = +0.34 ± 0.09 (Ep. 3.2), while in-tile control VLASS1QLCIR J134839.34+155648.8 stayed flat (4.72, 4.57, 4.57 mJy/bm).",
      "Packaged as ATEL_J134849_NEWBORN_LINER_JET.txt recommending immediate 1–40 GHz VLA spectroscopy and VLBA milliarcsecond imaging ahead of VLASS Epoch 4.2 (2026–2027); full analysis in Paper II (DOI 10.5281/zenodo.25534371).",
    ],
    figures: [
      {
        label: "Rising jet curve & spectrum",
        src: fig("mirong-radio-outflows.png"),
        alt: "Multi-panel radio outflow atlas highlighting SDSS J134849 rising monotonically by 55 percent in the top-left curve alongside its inverted synchrotron self-absorbed radio spectrum.",
        caption:
          "SDSS J134849.38+155902.0 (top-left panel of Paper II Fig. 2): steady +55% radio climb from 2019 to 2024 with a +5.9σ spectral flip into a compact self-absorbed jet.",
        howToRead:
          "Look at the very first box at top-left (J134849): unlike the fading stars below it, its radio brightness climbs relentlessly across every observation, while the right-hand panel shows its radio color flipping positive — the classic signature of a dense baby jet.",
      },
    ],
    publicationLink: {
      label: "Paper II on Zenodo (DOI)",
      href: PAPER_II_DOI_URL,
    },
    sourcePath:
      "campaigns/extragalactic_transients/4e_full_mirong_radio_census/submission_package/ATEL_J134849_NEWBORN_LINER_JET.txt",
  },
  {
    id: "cgcg-009-041",
    category: "Paper I published",
    distanceOrContext: "~500 million light-years away",
    title: "Dust-cloaked black hole meal & 1-in-10 shock outlier in CGCG 009-041",
    whatWeFound:
      "In May 2017, the heart of an ordinary, peaceful star-forming galaxy suddenly lit up in warm infrared light — releasing the equivalent of 2.3 billion years of total sunlight as a cloud of dust heated to 500 °C. Starting in 2018, four Very Large Array radio snapshots over 8 years watched a radio shockwave fade steadily by 60% right back down to the galaxy's quiet 1998 baseline, while nearby background beacons stayed flat.",
    whyItMatters:
      "Before 2017, CGCG 009-041 showed zero signs of an active black hole, and regular optical cameras missed the eruption behind its thick dust veil. Even more surprisingly, our follow-up physics test (Campaign 4C & Paper II) proved its radio wave fades much more steeply across frequencies than standard shockwave theory allows — making it the sole 1-in-10 outlier in the entire 154-galaxy census and pointing to either a fast-cooling magnetic blast or a population of superheated thermal electrons.",
    accent: "star",
    metrics: [
      { label: "Distance", value: "~500M light-yrs" },
      { label: "Infrared energy", value: "2.3B yrs of Sun" },
      { label: "8-yr radio fade", value: "-60% to floor" },
      { label: "Black hole mass", value: "~8.7M Suns" },
    ],
    technicalNotes: [
      "Host: CGCG 009-041 / IRAS 10243-0017 (z = 0.03457, d_L = 152 Mpc, pure BPT star-forming LIRG, A_V ≈ 2.3 mag, log M_BH = 6.94, zero prior AGN or catalog reports).",
      "Direct NASA NEOWISE-R L1b pixel difference (May 2017 vs 2014–2016): +79.2σ W2 / +111.3σ W1 (136.6σ combined, 0.26\" nuclear centroid), T_dust = 773 K (~500 °C), E_IR = 2.8 × 10^50 erg.",
      "4-epoch VLASS 3 GHz fade: 2.98 -> 1.72 -> 1.23 -> 1.20 mJy/bm (-60%, 8.35σ) returning to the 1998 FIRST-extrapolated SF floor (1.20 mJy/bm), while two in-tile controls stayed flat (V1.1/V4.1 = 0.907); 743 post-flare ZTF optical epochs stayed quiet.",
      "Campaign 4C + 4E shock test: standard Fermi DSA fails severely (χ² = 82.5 / 17 dof); aged exponential-cutoff / hot thermal-electron synchrotron succeeds (χ² = 5.3 / 15 dof, ΔBIC = -71; VLASS-SE α = -1.44 ± 0.39 across 2 epochs).",
    ],
    figures: [
      {
        label: "Infrared flash & radio fade",
        src: fig("cgcg009-multiband.png"),
        alt: "Three-panel evolution of CGCG 009-041 showing 14-year infrared stability and May 2017 eruption, 8-year VLASS radio fade versus flat nearby controls, and steady ZTF optical brightness.",
        caption:
          "CGCG 009-041 (Paper I Discovery 1): May 2017 infrared spike, 8-year radio fade back to its 1998 floor, and flat optical brightness.",
        howToRead:
          "Top: Six calm years of infrared light suddenly spike upward in May 2017 before cooling down. Middle: Blue radio measurements drop smoothly by 60% from 2018 to 2025 while gray reference stars stay flat. Bottom: Regular visible-light photos never see the hidden blast.",
      },
      {
        label: "Why its shock broke the textbook",
        src: fig("cgcg009-shock-physics.png"),
        alt: "Four-panel radio blastwave physics test comparing standard diffusive shock acceleration against an aged exponential-cutoff and thermal-electron model for CGCG 009-041.",
        caption:
          "Campaign 4C / Paper II Figure 4: Standard shock acceleration fails (χ² = 82.5) while an aged cutoff / thermal-electron model fits cleanly (χ² = 5.3).",
        howToRead:
          "The dashed textbook curve misses the steep drop at higher radio frequencies by a wide margin, whereas the solid aged-cutoff curve threads straight through every radio measurement — showing this shockwave cooled or accelerated electrons differently from the other 9 galaxies.",
      },
    ],
    publicationLink: {
      label: "Paper I on Zenodo (DOI)",
      href: PAPER_I_DOI_URL,
    },
    sourcePath: "targets/CGCG_009-041_IRAS10243/CONTEXT.md",
  },
  {
    id: "sdss-j112306",
    category: "Paper I published",
    distanceOrContext: "~2.1 billion light-years away",
    title: "An invisible 2023 black hole flash inside a galaxy collision",
    whatWeFound:
      "Between May and December 2023, the core of a quiet merging galaxy (SDSS J112306.14+020254.8) suddenly glowed with warm dust heated to roughly 675 °C — pouring out a billion years' worth of sunlight in infrared light — before fading cleanly back to normal in 2024. Across 602 visible-light photos and four radio sky scans, nothing appeared at all.",
    whyItMatters:
      "This galaxy is a \"post-starburst\" merger — the exact rare type of galaxy where star-shredding black hole events happen up to 100 times more often than average. Catching an eruption that stayed completely silent in visible light and radio waves proves how easily standard sky surveys miss entire black hole meals unless we watch the sky in infrared heat.",
    accent: "star",
    metrics: [
      { label: "Distance", value: "~2.1B light-yrs" },
      { label: "Dust heat", value: "~675 °C (949 K)" },
      { label: "Infrared energy", value: "1.0B yrs of Sun" },
      { label: "Optical & radio", value: "100% silent" },
    ],
    technicalNotes: [
      "Host: SDSS J112306.14+020254.8 (z = 0.13783, d_L = 650 Mpc, quiescent merging E+A post-starburst galaxy, EW(Hδ) = +6.59 Å, absent [O III], Hα in absorption, log M_BH = 7.58).",
      "Direct NASA NEOWISE-R pixel difference (May–Dec 2023 vs quiet reference): 14.4σ combined detection cleanly centered on the primary nucleus while ruling out the 10\" SE companion to 0.6–1.6σ.",
      "Energetics & multi-wavelength silence: T_dust = 949 K, E_IR = 1.2 × 10^50 erg; zero detections across 602 ZTF DR optical observations and all four VLASS 3 GHz epochs (2018–2025).",
    ],
    figures: [
      {
        label: "Galaxy photo & heat difference",
        src: fig("sdss-j112306-pixel-diff.png"),
        alt: "Optical image of the merging spiral galaxy SDSS J112306 alongside May 2023, December 2023, and May 2024 infrared difference images showing the temporary nuclear glow.",
        caption:
          "SDSS J112306.14+020254.8 (Paper I Discovery 2): merging host galaxy and direct infrared pixel-subtraction maps isolating the 2023 core flash.",
        howToRead:
          "Far left shows the colliding galaxy in visible light. The heat-difference maps subtract earlier calm years from 2023–2024: a bright white-yellow spot flares right at the main galaxy's center in 2023, then vanishes in May 2024, proving the neighboring galaxy did not cause it.",
      },
    ],
    publicationLink: {
      label: "Paper I on Zenodo (DOI)",
      href: PAPER_I_DOI_URL,
    },
    sourcePath: "targets/SDSS_J112306_020254/CONTEXT.md",
  },
  {
    id: "decam-asteroids",
    category: "Planetary defense",
    distanceOrContext: "Main Asteroid Belt (CTIO 4-meter telescope)",
    title: "19 undiscovered sub-kilometer asteroids pulled from archival noise",
    whatWeFound:
      "Using a custom GPU \"shift-and-stack\" search on archival images from a 4-meter telescope in Chile, we blindly discovered 19 uncatalogued space rocks — some 100 million times fainter than the naked eye can see. Every single rock was tracked cleanly across multiple nights and verified against more than 17,500 known objects in NASA's JPL database.",
    whyItMatters:
      "Large asteroids are mostly mapped, but hundreds of thousands of house-to-stadium-sized rocks still go uncatalogued. Our flagship discovery, D25U27, is a dark, carbon-rich rock roughly 450 meters wide tracked over 14.1 days across three nights with full three-color measurements — proving a desktop GPU can turn overlooked archival telescope images into official Minor Planet Center orbit discoveries.",
    accent: "star",
    metrics: [
      { label: "New asteroids", value: "19 verified" },
      { label: "Flagship rock", value: "~450 m wide" },
      { label: "Longest track", value: "14.1 days" },
      { label: "Official positions", value: "117 MPC records" },
    ],
    technicalNotes: [
      "Instrument: CTIO Blanco 4m DECam (observatory code W84), Apple Silicon MPS GPU shift-and-stack difference imaging down to VR = 25.5 mag.",
      "Orbit verification: 18 two-night + 1 three-night (D25U27) linkages passed exact topocentric ICRF 2-body Newtonian orbit fits (0.021\"–0.168\" RMS; unphysical hyperbolic linkage D25U38 rejected).",
      "Flagship D25U27: 6-element Keplerian orbit (a = 3.1040 AU, e = 0.1435, i = 1.359°, P = 5.47 yr, 0.139\" 9-epoch RMS) with Pan-STARRS-calibrated colors (g-r = +0.40 ± 0.13, r-i = -0.29 ± 0.17) matching a primitive C/B-type Themis-family asteroid.",
      "Packaged with 117 Gaia DR3 astrometric records in official MPC80 and ADES formats plus a compiled LaTeX manuscript.",
    ],
    figures: [
      {
        label: "Solar-system orbit map",
        src: fig("decam-19-asteroids.png"),
        alt: "Orbital map plotting 19 newly discovered main-belt asteroids by distance from the Sun and tilt against Jupiter's Kirkwood orbital resonance gaps.",
        caption:
          "Campaign 3F overview: 19 Newtonian-verified multi-night DECam asteroid discoveries mapped across the Main Belt.",
        howToRead:
          "Each dot marks one newly discovered asteroid by how far it orbits from the Sun (horizontal) and how tilted its path is (vertical). Notice how the rocks avoid Jupiter's dashed gravitational \"no-go\" lanes (Kirkwood gaps) — an independent sanity check that their computed orbits are real.",
      },
    ],
    publicationLink: {
      label: "Preprint on Zenodo (DOI)",
      href: DECAM_3F_DOI_URL,
    },
    sourcePath:
      "campaigns/planetary_defense/3f_decam_undiscovered_hunt/CONTEXT.md",
  },
  {
    id: "toi-6621",
    category: "Exoplanet candidate",
    distanceOrContext: "7.3 years of NASA TESS observations",
    title: "Hidden inner mini-Neptune orbiting TOI-6621 every two days",
    whatWeFound:
      "By masking a known outer planet candidate around the star TOI-6621 and searching 7.3 years of brightness measurements from NASA's TESS space telescope, we uncovered a hidden inner sibling: a warm mini-Neptune roughly 2.45 times Earth's width whipping around its star every 1.99 days.",
    whyItMatters:
      "Automated mission pipelines missed this planet completely, yet it shows up independently across all four multi-year TESS observing cycles (26 full sectors), locking its future transit clock in January 2027 to within 3 minutes. Statistical simulations give it a 99.7% raw chance of being a genuine planet, making it a prime multi-planet system once one nearby background star is cleared.",
    accent: "ice",
    metrics: [
      { label: "Planet size", value: "2.45× Earth" },
      { label: "Year length", value: "1.99 days" },
      { label: "False-alarm odds", value: "0.29% raw" },
      { label: "Time span", value: "7.3 yrs (26 sec)" },
    ],
    technicalNotes: [
      "Target: TIC 374908396 (TOI-6621), inner candidate period P = 1.986076 d, radius R_p = 2.45 ± 0.23 R⊕; absent from ExoFOP TOI/CTOI (independently noted in multi-sector SPOC TCE s0001-s0096:TCE_2 and Dec 2026 Zenodo preprints by Claybrook 2026 and Doos 2026).",
      "Recovered independently in all four TESS mission cycles (26 sectors total, 7.3 yr), locking January 2027 transit mid-times to within ±3.0 minutes.",
      "5-million-draw TRICERATOPS validation with ExoFOP Gemini-South 8m Zorro speckle curves lowers raw FPP to 0.29 ± 0.02% with zero multiplicity boost; stacked WCS difference image confirms the transit originates on-target.",
    ],
    figures: [
      {
        label: "6-panel planet proof sheet",
        src: fig("toi-6621-vetting.png"),
        alt: "Six-panel vetting sheet for TIC 374908396 showing the folded transit dip, sky difference image centered on the star, and consistent detections across four TESS mission cycles.",
        caption:
          "TOI-6621 inner mini-Neptune: folded transit dip, pixel-centered difference image, and independent recovery across 2018–2025.",
        howToRead:
          "Top-left shows hundreds of orbits stacked together so the tiny U-shaped dip in starlight stands out cleanly. The pixel-difference stamp checks that the dimming comes directly from the target star rather than a neighbor, and the multi-year panels confirm the dip repeats like clockwork.",
      },
    ],
    publicationLink: {
      label: "Research Note on Zenodo (DOI)",
      href: EXOPLANET_DOI_URL,
    },
    sourcePath: "targets/TIC_374908396_TOI-6621/CONTEXT.md",
  },
  {
    id: "toi-4296",
    category: "Exoplanet candidate",
    distanceOrContext: "8 years of 2-minute NASA TESS data",
    title: "Hidden rocky super-Earth on a tight orbit around TOI-4296",
    whatWeFound:
      "After masking two known outer planet candidates around the star TOI-4296, we spotted 79 repeating shadow crossings of a much smaller inner world — a rocky super-Earth roughly 1.67 times wider than Earth circling its star every 2.00 days.",
    whyItMatters:
      "Compact systems with three planets packed closely together are natural laboratories for understanding how planetary systems form and stay stable. Sharp ground-based imaging from the 4.1-meter SOAR telescope rules out hidden companion stars right next door, giving this inner world a conservative 96.4% raw probability of being a real rocky planet.",
    accent: "ice",
    metrics: [
      { label: "Planet size", value: "1.67× Earth" },
      { label: "Year length", value: "2.00 days" },
      { label: "Shadow crossings", value: "79 transits" },
      { label: "False-alarm odds", value: "3.56% raw" },
    ],
    technicalNotes: [
      "Target: TIC 72668830 (TOI-4296), inner super-Earth period P = 2.001 d, radius R_p = 1.67 R⊕ across 7 SPOC 2-minute sectors (8-year baseline).",
      "Survives leave-one-sector-out testing at 10.0σ, passes odd/even depth equality and WCS centroid tests, and clears close blends with archival SOAR 4.1m speckle imaging.",
      "TRICERATOPS raw FPP = 3.56% (conservative Likely Planet before multi-planet multiplicity boost).",
    ],
    figures: [
      {
        label: "6-panel planet proof sheet",
        src: fig("toi-4296-vetting.png"),
        alt: "Six-panel vetting sheet for TIC 72668830 showing the folded transit dip, odd-versus-even transit depth consistency, pixel centroid test, and multi-year stability.",
        caption:
          "TOI-4296 inner super-Earth: 7-sector TESS vetting, pixel centroid lock, and leave-one-sector-out stability check.",
        howToRead:
          "Even and odd orbits match in depth (ruling out a twin-star eclipse), the brightness drop stays centered on TOI-4296's exact pixels, and removing any single observing month still leaves a clear 10-sigma planet dip.",
      },
    ],
    publicationLink: {
      label: "Research Note on Zenodo (DOI)",
      href: EXOPLANET_DOI_URL,
    },
    sourcePath: "targets/TIC_72668830_TOI-4296/CONTEXT.md",
  },
];

export const RESEARCH_TRACKS: ResearchTrack[] = [
  {
    id: "transients",
    label: "Extragalactic",
    headline: "Hidden black hole eruptions & radio shockwaves across 154+ galaxies",
    intro:
      "From a blind 10.5-year infrared scan of 1,147 quiet galaxies (Paper I, DOI 10.5281/zenodo.25516086) to a 100%-complete 30-year radio census of all 154 known dust-cloaked galaxy flares (Paper II, DOI 10.5281/zenodo.25534371), this track uncovers black hole meals that ordinary optical telescopes never see.",
    findings: [
      {
        title: "4 brand-new buried TDE radio shockwaves (+2 weak-AGN outflows)",
        metric: "10×–50× excess radio",
        whatWeFound:
          "Four distant galaxies (J155437, J132259, J114922, J083536) stayed completely invisible in 7 years of optical sky alerts and X-ray catalogs, yet flared brightly at 3 GHz radio frequencies 1.4 to 7.2 years after their infrared dust echoes — verified against steady background stars in the same images.",
        whyItMatters:
          "Proves a sizeable population of star-shredding black hole shockwaves lurks behind thick dust clouds, shining 10 to 50 times brighter in radio light than normal star formation while staying hidden from optical surveys.",
      },
      {
        title: "The \"Seyfert desert\" & 94.1% radio zoom trap",
        metric: "0/39 Seyferts, 94.1% trap",
        whatWeFound:
          "In nearby space, 22% of quiet non-Seyfert galaxies launched compact radio shockwaves after an infrared flare, versus 0 out of 39 already-active Seyfert galaxies. Meanwhile, 16 of 17 apparent \"ultra-steep\" radio matches between two surveys turned out to be telescope-resolution illusions.",
        whyItMatters:
          "Cleanly links these radio fireballs to sudden one-off tidal disruptions (larger infrared blasts around lighter black holes) while preventing future radio surveys from chasing false-alarm extended galaxy disks.",
      },
      {
        title: "Paper I discoveries & ZTF25aajznaa core turn-on",
        metric: "DOI 10.5281/zenodo.25516086",
        whatWeFound:
          "Our blind infrared scan of 12,044 galaxy-years uncovered CGCG 009-041 and SDSS J112306 (published in Paper I), while a companion optical scan of 860 ZTF objects caught ZTF25aajznaa — an unreported 2024–2025 brightening in a merging spiral galaxy.",
        whyItMatters:
          "Shows how combining infrared heat, visible-light monitoring, and radio follow-up catches rare black hole awakenings that slip past automated alert brokers.",
      },
    ],
    figures: [
      {
        label: "ZTF25aajznaa 2024–2025 turn-on",
        src: fig("ztf25aajznaa-deep-vet.png"),
        alt: "Six-panel multi-wavelength vetting sheet for ZTF25aajznaa showing the merging spiral host, 7-year optical brightening, infrared light curve, and 18-catalog audit.",
        caption:
          "ZTF25aajznaa (Campaign 4A companion lead): unreported 2024–2025 optical brightening in a merging galaxy with zero prior radio, X-ray, or live TNS reports.",
        howToRead:
          "Top-left shows the merging galaxy; the optical light curves climb steadily by nearly one full magnitude in 2024–2025 after years of quiet behavior, pointing to a black hole waking up or an extreme nuclear transient.",
      },
      {
        label: "CGCG 009-041 shock outlier test",
        src: fig("cgcg009-shock-physics.png"),
        alt: "Four-panel shockwave model comparison showing canonical Fermi shock acceleration failing on CGCG 009-041 while an aged cutoff model fits tightly.",
        caption:
          "Campaign 4C / Paper II shock test: explaining why CGCG 009-041 stands alone as a 1-in-10 outlier among dusty radio outflows.",
        howToRead:
          "Standard shock models predict a gentle slope across radio wavelengths (dashed line), but CGCG 009-041 plunges sharply at higher frequencies — requiring either fast magnetic cooling or hot thermal electrons.",
      },
    ],
  },
  {
    id: "exoplanets",
    label: "Exoplanets",
    headline: "Finding missed worlds and cleaning up planet catalogs",
    intro:
      "We scanned 4,841 stars from NASA's TESS archive using a custom neural network on Apple Silicon, then audited official candidate lists to remove false alarms and keep James Webb Space Telescope schedules accurate.",
    findings: [
      {
        title: "4,841 stars scanned with a local neural network",
        metric: "240 signals vetted",
        whatWeFound:
          "Searched quiet red dwarfs, 676 known multi-planet hosts, and 3,865 stars whose light curves had never been searched by NASA's short-cadence pipeline, scoring every dip with a custom PyTorch 1D neural network plus five physics checks.",
        whyItMatters:
          "Automated space-mission searches miss multi-planet inner siblings like TOI-6621 and TOI-4296; lightweight local AI models can re-mine public NASA archives in hours.",
      },
      {
        title: "15 false-alarm \"planets\" ready to retire",
        metric: "72 official TOIs audited",
        whatWeFound:
          "Checked 72 official NASA TESS Objects of Interest for hidden secondary eclipses and off-target pixel shifts, proving 15 are actually pairs of eclipsing stars pretending to be planets.",
        whyItMatters:
          "Saves expensive ground-based telescopes from wasting scarce observing nights trying to confirm worlds that do not actually exist.",
      },
      {
        title: "12 drifting planet clocks updated for JWST",
        metric: "47 planet orbits re-timed",
        whatWeFound:
          "Tracked multi-year transit timing across 5 to 7 years of space data (including TOI-270 c and KELT-1 b) and found 12 worlds whose predicted crossing times will drift by 10 minutes or more by 2027.",
        whyItMatters:
          "The James Webb Space Telescope books observations down to the minute; refreshed schedules keep astronomers from pointing at a star too early or too late to sample a planet's atmosphere.",
      },
    ],
  },
  {
    id: "asteroids",
    label: "Asteroids",
    headline: "Finding faint space rocks and timing how fast they tumble",
    intro:
      "Using GPU image stacking on public telescope frames lets a laptop discover unseen sub-kilometer asteroids, measure asteroid spin rates from space, and track known near-Earth impact risks.",
    findings: [
      {
        title: "19 uncatalogued DECam asteroids with verified orbits",
        metric: "117 MPC measurements",
        whatWeFound:
          "Tracked 18 two-night and 1 three-night undiscovered asteroids down to magnitude 25.5, anchored by a 450-meter dark Themis-family rock (D25U27) with full three-color measurements.",
        whyItMatters:
          "Demonstrates a repeatable archival pipeline that extracts real, Minor Planet Center-ready asteroid discoveries from telescope images already sitting in public archives.",
      },
      {
        title: "7 first-ever secure asteroid spin periods from space",
        metric: "Highest quality grade",
        whatWeFound:
          "Used uninterrupted 5-day brightness curves from NASA's TESS space telescope to measure crisp spin periods for seven asteroids that never had reliable rates before — including (4237) Raushenbakh spinning once every 4.19 hours.",
        whyItMatters:
          "Ground telescopes get interrupted by sunrise every few hours, creating spin-rate ambiguity; continuous space observations reveal an asteroid's true tumbling speed and elongated potato-like shape.",
      },
      {
        title: "375+ blind recoveries & 2024 YR4 spotted 8.4 years early",
        metric: "2,283 Sentry risks tracked",
        whatWeFound:
          "A single 31-square-degree TESS GPU sweep blindly recovered 375 known asteroids (including 6 Mars-crossers), and our archival precovery pipeline located historic Subaru telescope images of near-Earth asteroid 2024 YR4 taken 8.4 years before its discovery.",
        whyItMatters:
          "Finding an asteroid in old photos taken years earlier shrinks its orbit uncertainty dramatically — the fastest way planetary-defense teams rule out future Earth impact probabilities.",
      },
    ],
    figures: [
      {
        label: "Asteroid (4237) Raushenbakh spin curve",
        src: fig("asteroid-spin-4237.png"),
        alt: "Continuous 5-day space light curve and frequency chart for asteroid 4237 Raushenbakh revealing a 4.194-hour rotation period.",
        caption:
          "Space-based rotation discovery: asteroid (4237) Raushenbakh tumbling once every 4.194 hours across 5 continuous days of TESS data.",
        howToRead:
          "As an irregularly shaped asteroid spins, its wider and narrower faces reflect more or less sunlight, tracing a smooth two-humped wave every 4.19 hours. The sharp spike in the lower chart locks down the exact spin rate.",
      },
    ],
  },
  {
    id: "compact",
    label: "Black holes & LISA",
    headline: "Invisible dark companions and gravitational-wave pairs",
    intro:
      "By measuring tiny gravitational wobbles in stars mapped by Europe's Gaia satellite and fast brightness ripples in TESS data, we hunt quiet stellar-mass black holes and ultra-tight star pairs that will hum in gravitational waves.",
    findings: [
      {
        title: "6 Gold & 4 Silver dormant neutron-star / black-hole leads",
        metric: "3,500 Gaia orbits · 20/21 NSs recovered",
        whatWeFound:
          "Screened 3,500 Gaia DR3 binary orbits down to 420 strict dark-companion systems — blindly rediscovering 2/2 DR3 black holes (Gaia BH1, BH2) and 20/21 El-Badry et al. (2024) neutron stars — then ran full covariance Monte Carlo, TESS/ZTF/SED/X-ray/radio deep vetting to promote 6 Gold neutron-star leads (led by bright AstroSpectroSB1 systems 6687541573416724608 and 3416706995764557568) plus 4 Silver Gaia DR4/RV targets.",
        whyItMatters:
          "Most neutron stars and black holes in our Milky Way are quiet and emit zero X-rays. Watching visible companion stars wobble in space is our cleanest way to map the Galaxy's hidden graveyard of dark stellar remnants ahead of Gaia DR4.",
      },
      {
        title: "5 ultra-compact star pairs bright to the future LISA mission",
        metric: "3 previously uncatalogued",
        whatWeFound:
          "Scanned 50 dense stellar remnants at 20-second speed for orbits shorter than 100 minutes, uncovering five ultra-fast pairs led by a candidate cycling every 4.34 minutes.",
        whyItMatters:
          "Two dead stars whipping around each other every few minutes ripple spacetime continuously — serving as golden \"verification beacons\" to calibrate NASA and ESA's upcoming LISA space gravitational-wave observatory.",
      },
    ],
    figures: [
      {
        label: "Gaia dark-companion map",
        src: fig("gaia-bh-ns-map.png"),
        alt: "Discovery map of Gaia DR3 wobbling binary stars separating normal double stars from dormant neutron star and black hole companions including Gaia BH1, BH2, and NS1.",
        caption:
          "Gaia DR3 astrometric wobble map: blindly recovering Gaia BH1, BH2, and 20/21 El-Badry+24 neutron stars alongside 6 Gold & 4 Silver dark-companion leads.",
        howToRead:
          "Objects above the curved boundary wobble too strongly to be explained by an ordinary bright partner star — meaning the unseen companion must be either a dense neutron star or a dormant black hole.",
      },
      {
        label: "LISA gravitational-wave targets",
        src: fig("lisa-binaries-map.png"),
        alt: "Gravitational-wave strain versus frequency chart showing ultra-compact binary candidates rising above the future LISA space observatory sensitivity curve.",
        caption:
          "Campaign 2A LISA forecast: ultra-short-period binary candidates plotted directly against LISA's 4-year gravitational-wave sensitivity curve.",
        howToRead:
          "Anything rising above the curved sensitivity floor will be audible to the LISA space antenna in gravitational waves — the higher above the curve, the louder the continuous cosmic hum.",
      },
    ],
  },
  {
    id: "stars",
    label: "Stellar activity",
    headline: "Monster stellar flares, triple stars, and crumbling debris",
    intro:
      "Ordinary planet-hunting pipelines throw away sudden brightness spikes and messy dips as \"noise.\" Mining those discarded signals maps space weather around nearby worlds and catches rare multi-star architectures.",
    findings: [
      {
        title: "643 superflares mapped across 45 planet-hosting red dwarfs",
        metric: "Proxima Cen & GJ 896 A",
        whatWeFound:
          "Measured flare energies and frequencies across 45 nearby small stars with known planets, catching 235 violent eruptions on our closest neighbor Proxima Centauri and 126 superflares on GJ 896 A reaching thousands of times our Sun's biggest modern storms.",
        whyItMatters:
          "Small red dwarfs are the most common stars in the universe, but frequent radiation blasts can strip away an orbiting planet's atmosphere — helping astronomers judge which nearby rocky worlds might actually remain habitable.",
      },
      {
        title: "29 triple-star eclipsers & 6 white-dwarf debris dippers",
        metric: "8 extra-eclipse systems",
        whatWeFound:
          "Built a custom dip-preserving filter to search for asymmetric comet tails, third stars eclipsing tight binary pairs, and shattered asteroid debris crossing in front of burned-out white dwarf stars.",
        whyItMatters:
          "Debris transiting white dwarfs reveals the raw rocky ingredients of destroyed planetary systems — a direct preview of what could happen to our own solar system billions of years from now.",
      },
    ],
  },
];

export const GLOSSARY_TERMS: GlossaryTerm[] = [
  {
    term: "Tidal Disruption Event (TDE)",
    plainMeaning:
      "A star shredded by a giant black hole's gravity after wandering too close, unleashing a massive flash and an expanding shockwave.",
  },
  {
    term: "Infrared \"dust echo\"",
    plainMeaning:
      "Thick cosmic dust blocks visible light like smoke around a campfire, absorbs the hidden blast, and re-glows as warm infrared heat.",
  },
  {
    term: "Radio synchrotron outflow",
    plainMeaning:
      "Fast debris slamming into gas accelerates electrons in magnetic fields, making the galaxy core shine in radio waves years after the flare.",
  },
  {
    term: "Shift-and-stack & transit",
    plainMeaning:
      "Planets betray themselves by dimming their star on a steady clock; faint asteroids emerge when you stack dozens of frames along their motion.",
  },
];

export const WORKFLOW_STEPS = [
  {
    title: "Stream open space archives",
    body: "Pull calibrated brightness logs, spectra, and radio or infrared snapshots straight from public NASA, ESA, and ground-telescope archives — the exact same data professional observatories use.",
  },
  {
    title: "Vet rigorously on one laptop",
    body: "Run GPU shift-and-stack, direct pixel subtraction, a local neural network transit vetter, physical shockwave fits, and comparison checks against flat control stars in the exact same images.",
  },
  {
    title: "Publish transparent proof",
    body: "Every promoted finding lands in a self-contained dossier with reproducible code, publication-grade charts, Zenodo preprints, and official ExoFOP, Minor Planet Center, or Astronomer's Telegram reports.",
  },
];

export const COMPONENT_CREDITS = [
  {
    name: "Orbital Hero Section",
    author: "@yura",
    href: "https://21st.dev/@yura/components/orbital-hero-section",
  },
  {
    name: "Spotlight",
    author: "@kevingirelli",
    href: "https://21st.dev/@kevingirelli/components/spotlight",
  },
  {
    name: "Animated Tabs",
    author: "@educalvolpz",
    href: "https://21st.dev/@educalvolpz/components/animated-tabs",
  },
  {
    name: "Number Ticker",
    author: "@shadcnspace",
    href: "https://21st.dev/@shadcnspace/components/number-ticker-01",
  },
];
