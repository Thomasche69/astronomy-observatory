import { useEffect, useState } from "react";
import {
  BookOpen,
  ChevronDown,
  Expand,
  ExternalLink,
  Flame,
  Orbit,
  Pause,
  Play,
  Radar,
  Sparkles,
  Telescope,
  X,
} from "lucide-react";

import AnimatedTabs from "@/components/ui/animated-tabs";
import NumberTicker from "@/components/ui/number-ticker";
import { OrbitalHeroSection } from "@/components/ui/orbital-hero-section";
import { Spotlight } from "@/components/ui/spotlight";
import {
  BIG_PICTURE_PILLARS,
  COMPONENT_CREDITS,
  FLAGSHIP_DISCOVERIES,
  GITHUB_REPO_URL,
  GLOSSARY_TERMS,
  HERO_STATS,
  ORCID_URL,
  PAPER_I_DOI_URL,
  PAPER_II_DOI_URL,
  RESEARCH_TRACKS,
  WORKFLOW_STEPS,
  type DiscoveryFigure,
  type FlagshipDiscovery,
} from "@/data/findings";

function useNarrowViewport(query = "(max-width: 767px)") {
  const [narrow, setNarrow] = useState(false);

  useEffect(() => {
    const media = window.matchMedia(query);
    const sync = () => setNarrow(media.matches);
    sync();
    media.addEventListener("change", sync);
    return () => media.removeEventListener("change", sync);
  }, [query]);

  return narrow;
}

const TRACK_ICONS: Record<string, React.ReactNode> = {
  transients: <Telescope className="h-4 w-4" aria-hidden="true" />,
  exoplanets: <Orbit className="h-4 w-4" aria-hidden="true" />,
  asteroids: <Radar className="h-4 w-4" aria-hidden="true" />,
  compact: <Sparkles className="h-4 w-4" aria-hidden="true" />,
  stars: <Flame className="h-4 w-4" aria-hidden="true" />,
};

interface TechnicalDrawerProps {
  notes: string[];
  sourcePath: string;
}

function TechnicalDrawer({ notes, sourcePath }: TechnicalDrawerProps) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-4 border-t border-border pt-3.5">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-sm"
      >
        <ChevronDown
          className={`h-3.5 w-3.5 transition-transform duration-200 ${
            open ? "rotate-180" : ""
          }`}
          aria-hidden="true"
        />
        <span>{open ? "Hide technical verification" : "Show technical verification"}</span>
      </button>

      {open ? (
        <div className="mt-3 rounded-xl border border-border bg-plate/80 p-4 text-xs leading-relaxed text-muted-foreground">
          <ul className="space-y-2">
            {notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
          <p className="mt-3 border-t border-border pt-2.5 font-mono text-xs text-foreground/70">
            Workspace record: {sourcePath}
          </p>
        </div>
      ) : null}
    </div>
  );
}

interface PlateViewerProps {
  figures: DiscoveryFigure[];
  discoveryTitle: string;
  onInspect: (figure: DiscoveryFigure) => void;
  eager?: boolean;
  panoramic?: boolean;
}

function PlateViewer({
  figures,
  discoveryTitle,
  onInspect,
  eager = false,
  panoramic = false,
}: PlateViewerProps) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const current = figures[selectedIndex] ?? figures[0];

  return (
    <div>
      {figures.length > 1 ? (
        <div
          className="mb-2.5 flex flex-wrap gap-2"
          role="group"
          aria-label={`Choose diagnostic chart for ${discoveryTitle}`}
        >
          {figures.map((fig, index) => {
            const active = index === selectedIndex;
            return (
              <button
                key={fig.label}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedIndex(index)}
                className={`rounded-full border px-3 py-1 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                  active
                    ? "border-brand/60 bg-brand/15 text-foreground"
                    : "border-white/12 bg-plate text-muted-foreground hover:border-white/25 hover:text-foreground"
                }`}
              >
                {fig.label}
              </button>
            );
          })}
        </div>
      ) : null}

      <button
        type="button"
        onClick={() => onInspect(current)}
        className="group relative block w-full overflow-hidden rounded-xl border border-white/10 bg-plate text-left transition-colors hover:border-white/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        aria-label={`Open full-size chart: ${current.caption}`}
      >
        <img
          src={current.src}
          alt={current.alt}
          className={`${
            panoramic ? "max-h-[440px] p-2" : "aspect-[16/10] p-1"
          } w-full bg-plate object-contain transition-opacity duration-200 group-hover:opacity-95`}
          loading={eager ? "eager" : "lazy"}
        />
        <span className="absolute right-3 bottom-3 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-background/85 px-3 py-1.5 text-xs text-foreground backdrop-blur-md">
          <Expand className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Inspect chart</span>
        </span>
      </button>

      <div className="mt-3 rounded-xl border border-border bg-plate/70 p-3.5">
        <p className="text-xs leading-relaxed text-foreground/90">
          <span className="font-medium text-brand">How to read this chart: </span>
          {current.howToRead}
        </p>
      </div>
    </div>
  );
}

interface DiscoveryCardProps {
  item: FlagshipDiscovery;
  onInspect: (figure: DiscoveryFigure) => void;
}

function DiscoveryCard({ item, onInspect }: DiscoveryCardProps) {
  const accentText = item.accent === "ice" ? "text-telemetry" : "text-brand";
  const accentColor =
    item.accent === "ice" ? "var(--telemetry)" : "var(--brand)";

  return (
    <Spotlight
      asChild
      color={accentColor}
      size={380}
      className="flex flex-col justify-between rounded-2xl border border-border bg-card/85 p-6 sm:p-7"
    >
      <article className="flex h-full flex-col justify-between">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className={`font-mono text-xs ${accentText}`}>
              {item.distanceOrContext}
            </span>
            {item.publicationLink ? (
              <a
                href={item.publicationLink.href}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-full border border-brand/35 bg-brand/10 px-2.5 py-0.5 text-xs font-medium text-brand transition-colors hover:border-brand/60 hover:bg-brand/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span>{item.publicationLink.label}</span>
                <ExternalLink className="h-3 w-3" aria-hidden="true" />
              </a>
            ) : (
              <span className="rounded-full border border-white/12 bg-plate px-2.5 py-0.5 text-xs text-muted-foreground">
                {item.category}
              </span>
            )}
          </div>

          <h3 className="mt-3 text-xl font-medium tracking-[-0.02em] text-foreground sm:text-2xl">
            {item.title}
          </h3>

          <div className="mt-4 space-y-3 text-sm leading-relaxed">
            <p className="text-foreground/90">
              <span className="font-medium text-foreground">What we found: </span>
              {item.whatWeFound}
            </p>
            <p className="text-muted-foreground">
              <span className={`font-medium ${accentText}`}>Why it matters: </span>
              {item.whyItMatters}
            </p>
          </div>
        </div>

        <div className="mt-6">
          <PlateViewer
            figures={item.figures}
            discoveryTitle={item.title}
            onInspect={onInspect}
          />

          <dl className="mt-5 grid grid-cols-2 gap-4 border-t border-border pt-4 sm:grid-cols-4">
            {item.metrics.map((metric) => (
              <div key={metric.label}>
                <dt className="text-xs text-muted-foreground">{metric.label}</dt>
                <dd className="mt-1 font-mono text-sm font-medium text-foreground tabular-nums">
                  {metric.value}
                </dd>
              </div>
            ))}
          </dl>

          <TechnicalDrawer
            notes={item.technicalNotes}
            sourcePath={item.sourcePath}
          />
        </div>
      </article>
    </Spotlight>
  );
}

export default function App() {
  const narrow = useNarrowViewport();
  const [orbitPaused, setOrbitPaused] = useState(false);
  const [activeTrackId, setActiveTrackId] = useState(RESEARCH_TRACKS[0].id);
  const [trackFigureIndex, setTrackFigureIndex] = useState(0);
  const [lightbox, setLightbox] = useState<DiscoveryFigure | null>(null);

  const activeTrack =
    RESEARCH_TRACKS.find((track) => track.id === activeTrackId) ??
    RESEARCH_TRACKS[0];

  const activeTrackFigures = activeTrack.figures ?? [];
  const currentTrackFigure =
    activeTrackFigures[trackFigureIndex] ?? activeTrackFigures[0];

  const handleTrackChange = (nextId: string) => {
    setActiveTrackId(nextId);
    setTrackFigureIndex(0);
  };

  useEffect(() => {
    if (!lightbox) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [lightbox]);

  const [leadDiscovery, ...secondaryDiscoveries] = FLAGSHIP_DISCOVERIES;

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* Compact top navigation floating quietly inside the hero sky */}
      <header className="absolute inset-x-0 top-0 z-30">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5 sm:px-10">
          <a
            href="#top"
            className="flex items-center gap-2.5 rounded-md text-sm font-medium tracking-tight text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span className="inline-block h-2 w-2 rounded-full bg-brand shadow-sm shadow-brand/60" />
            <span>Astronomy Observatory</span>
          </a>

          <nav aria-label="Page sections" className="flex items-center gap-6">
            <a
              href="#big-picture"
              className="hidden text-sm text-muted-foreground transition-colors hover:text-foreground md:inline"
            >
              Why it matters
            </a>
            <a
              href="#discoveries"
              className="hidden text-sm text-muted-foreground transition-colors hover:text-foreground sm:inline"
            >
              Discoveries
            </a>
            <a
              href="#tracks"
              className="hidden text-sm text-muted-foreground transition-colors hover:text-foreground sm:inline"
            >
              All tracks
            </a>
            <a
              href="#method"
              className="hidden text-sm text-muted-foreground transition-colors hover:text-foreground md:inline"
            >
              How it works
            </a>
            <button
              type="button"
              onClick={() => setOrbitPaused((p) => !p)}
              aria-pressed={orbitPaused}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-card/60 px-3 py-1.5 text-xs text-muted-foreground backdrop-blur-md transition-colors hover:border-white/30 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {orbitPaused ? (
                <>
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Resume orbits</span>
                </>
              ) : (
                <>
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Pause orbits</span>
                </>
              )}
            </button>
          </nav>
        </div>
      </header>

      {/* Hero built around 21st.dev OrbitalHeroSection */}
      <section id="top" className="relative min-h-[88svh] w-full md:min-h-[700px]">
        <OrbitalHeroSection
          focus={narrow ? [0.5, 0.84] : [0.74, 0.44]}
          scrim={narrow ? "top" : "left"}
          scrimStrength={narrow ? 0.94 : 0.92}
          viewRadius={narrow ? 2.2 : 3.2}
          lead={narrow ? 0.04 : 0.12}
          glow={narrow ? 0.55 : 1}
          paused={orbitPaused}
          starCount={1200}
        >
          <div className="mx-auto flex min-h-[88svh] max-w-6xl flex-col justify-between px-6 pt-28 pb-10 sm:px-10 md:min-h-[700px] md:pt-36 md:pb-12">
            <div className="max-w-xl">
              <p className="text-sm text-brand">
                Independent desk-side astrophysics log
              </p>

              <h1 className="mt-3 text-4xl font-medium leading-[1.06] tracking-[-0.03em] text-foreground sm:text-5xl lg:text-6xl">
                Hidden cosmic discoveries from public telescope archives
              </h1>

              <p className="mt-5 max-w-lg text-base leading-relaxed text-muted-foreground sm:text-lg">
                Space agencies release far more sky data than astronomers can
                inspect by hand. Using public NASA, ESA, and ground-telescope
                archives on one laptop, this project uncovered dust-cloaked
                black hole meals, a newborn jet switching on right now, two
                missed exoplanets, and nineteen undiscovered asteroids.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3">
                <a
                  href="#discoveries"
                  className="rounded-full bg-foreground px-5 py-2.5 text-sm font-medium text-background transition hover:bg-foreground/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
                >
                  Explore the discoveries
                </a>
                <a
                  href="#big-picture"
                  className="rounded-full border border-white/20 bg-background/40 px-5 py-2.5 text-sm text-foreground/90 backdrop-blur-sm transition hover:border-white/40 hover:bg-background/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  Why this work matters
                </a>
                <a
                  href={PAPER_II_DOI_URL}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-full border border-brand/35 bg-brand/10 px-4 py-2.5 text-sm text-brand backdrop-blur-sm transition hover:border-brand/60 hover:bg-brand/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Paper II on Zenodo</span>
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
                <a
                  href={PAPER_I_DOI_URL}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-full border border-white/20 bg-background/40 px-4 py-2.5 text-sm text-foreground/90 backdrop-blur-sm transition hover:border-white/40 hover:bg-background/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Paper I</span>
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </div>
            </div>

            {/* Quiet telemetry strip anchored inside hero */}
            <div className="mt-14 grid grid-cols-2 gap-6 border-t border-white/10 pt-7 sm:grid-cols-4">
              {HERO_STATS.map((stat) => (
                <div key={stat.label}>
                  <div className="font-mono text-2xl font-medium tracking-tight text-foreground tabular-nums sm:text-3xl">
                    <NumberTicker
                      end={stat.value}
                      suffix={stat.suffix}
                      duration={1.5}
                    />
                  </div>
                  <div className="mt-1 text-sm font-medium text-foreground/90">
                    {stat.label}
                  </div>
                  <div className="mt-0.5 text-xs text-muted-foreground">
                    {stat.detail}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </OrbitalHeroSection>
      </section>

      <main className="mx-auto max-w-6xl px-6 sm:px-10">
        {/* Section 0: Plain-English Big Picture Primer */}
        <section
          id="big-picture"
          className="border-b border-border py-16 sm:py-20"
        >
          <div className="max-w-2xl">
            <h2 className="text-3xl font-medium tracking-[-0.025em] text-foreground sm:text-4xl">
              Start here: why these discoveries matter
            </h2>
            <p className="mt-3 text-base leading-relaxed text-muted-foreground">
              No astronomy background required. Every search in this observatory
              tackles one of three open puzzles in modern space science — using
              the exact same public telescope images that professional teams
              rely on.
            </p>
          </div>

          <div className="mt-8 grid gap-6 md:grid-cols-3">
            {BIG_PICTURE_PILLARS.map((pillar) => (
              <div
                key={pillar.title}
                className="rounded-2xl border border-border bg-card/70 p-6"
              >
                <p
                  className={`text-xs font-medium ${
                    pillar.accent === "ice" ? "text-telemetry" : "text-brand"
                  }`}
                >
                  {pillar.question}
                </p>
                <h3 className="mt-2.5 text-lg font-medium tracking-[-0.015em] text-foreground">
                  {pillar.title}
                </h3>
                <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                  {pillar.explanation}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Section 1: Flagship Discoveries */}
        <section id="discoveries" className="py-16 sm:py-24">
          <div className="max-w-2xl">
            <h2 className="text-3xl font-medium tracking-[-0.025em] text-foreground sm:text-4xl">
              Headline discoveries
            </h2>
            <p className="mt-3 text-base leading-relaxed text-muted-foreground">
              Seven standout results across distant black holes, our own solar
              system, and nearby planets. Each card explains what happened in
              plain English, why scientists care, and how to read the real
              telescope chart — with full technical numbers tucked neatly
              underneath.
            </p>
          </div>

          {/* Lead flagship feature: panoramic full-width showcase */}
          <Spotlight
            asChild
            color={
              leadDiscovery.accent === "ice"
                ? "var(--telemetry)"
                : "var(--brand)"
            }
            size={520}
            className="mt-10 rounded-2xl border border-border bg-card/85 transition-colors"
          >
            <article className="space-y-6 p-6 sm:p-8">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs text-brand">
                    {leadDiscovery.distanceOrContext}
                  </span>
                  {leadDiscovery.publicationLink ? (
                    <a
                      href={leadDiscovery.publicationLink.href}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded-full border border-brand/35 bg-brand/10 px-2.5 py-0.5 text-xs font-medium text-brand transition-colors hover:border-brand/60 hover:bg-brand/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <span>{leadDiscovery.publicationLink.label}</span>
                      <ExternalLink className="h-3 w-3" aria-hidden="true" />
                    </a>
                  ) : (
                    <span className="rounded-full border border-brand/35 bg-brand/10 px-2.5 py-0.5 text-xs font-medium text-brand">
                      {leadDiscovery.category}
                    </span>
                  )}
                </div>

                <h3 className="mt-3 max-w-3xl text-2xl font-medium tracking-[-0.02em] text-foreground sm:text-3xl">
                  {leadDiscovery.title}
                </h3>

                <div className="mt-4 grid gap-6 text-sm leading-relaxed md:grid-cols-2 sm:text-base">
                  <p className="text-foreground/90">
                    <span className="font-medium text-foreground">
                      What we found:{" "}
                    </span>
                    {leadDiscovery.whatWeFound}
                  </p>
                  <p className="text-muted-foreground">
                    <span className="font-medium text-brand">
                      Why it matters:{" "}
                    </span>
                    {leadDiscovery.whyItMatters}
                  </p>
                </div>
              </div>

              <PlateViewer
                figures={leadDiscovery.figures}
                discoveryTitle={leadDiscovery.title}
                onInspect={setLightbox}
                eager
                panoramic
              />

              <dl className="grid grid-cols-2 gap-4 border-t border-border pt-5 sm:grid-cols-4">
                {leadDiscovery.metrics.map((metric) => (
                  <div key={metric.label}>
                    <dt className="text-xs text-muted-foreground">
                      {metric.label}
                    </dt>
                    <dd className="mt-1 font-mono text-base font-medium text-foreground tabular-nums">
                      {metric.value}
                    </dd>
                  </div>
                ))}
              </dl>

              <TechnicalDrawer
                notes={leadDiscovery.technicalNotes}
                sourcePath={leadDiscovery.sourcePath}
              />
            </article>
          </Spotlight>

          {/* Six secondary flagship cards in 3 balanced rows of 2 */}
          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            {secondaryDiscoveries.map((item) => (
              <DiscoveryCard
                key={item.id}
                item={item}
                onInspect={setLightbox}
              />
            ))}
          </div>
        </section>

        {/* Section 2: Interactive 5-Track Browser using 21st.dev AnimatedTabs */}
        <section id="tracks" className="border-t border-border py-16 sm:py-24">
          <div className="max-w-2xl">
            <h2 className="text-3xl font-medium tracking-[-0.025em] text-foreground sm:text-4xl">
              Explore all five research tracks
            </h2>
            <p className="mt-3 text-base leading-relaxed text-muted-foreground">
              Switch tracks to browse every completed campaign — from buried
              galaxy flares and missed exoplanets to tumbling asteroids,
              sleeping Milky Way black holes, and violent red-dwarf superflares.
            </p>
          </div>

          <div className="mt-8">
            <AnimatedTabs
              tabs={RESEARCH_TRACKS.map((track) => ({
                id: track.id,
                label: track.label,
                icon: TRACK_ICONS[track.id],
              }))}
              activeTab={activeTrackId}
              onChange={handleTrackChange}
              variant="pill"
              layoutId="observatory-tracks"
            />
          </div>

          <div
            role="tabpanel"
            aria-labelledby={`observatory-tracks-tab-${activeTrack.id}`}
            className="mt-8"
          >
            <div className="max-w-2xl">
              <h3 className="text-xl font-medium text-foreground sm:text-2xl">
                {activeTrack.headline}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground sm:text-base">
                {activeTrack.intro}
              </p>
            </div>

            <div
              className={`mt-6 grid gap-5 ${
                activeTrack.findings.length === 2
                  ? "md:grid-cols-2"
                  : "md:grid-cols-3"
              }`}
            >
              {activeTrack.findings.map((finding) => (
                <Spotlight
                  key={finding.title}
                  asChild
                  color="var(--brand)"
                  size={300}
                  className="flex flex-col justify-between rounded-xl border border-border bg-card/80 p-5 sm:p-6"
                >
                  <div>
                    <div className="font-mono text-xs text-telemetry">
                      {finding.metric}
                    </div>
                    <h4 className="mt-2 font-display text-lg font-medium text-foreground">
                      {finding.title}
                    </h4>
                    <p className="mt-2.5 text-sm leading-relaxed text-foreground/85">
                      {finding.whatWeFound}
                    </p>
                    <p className="mt-3.5 border-t border-border pt-3 text-xs leading-relaxed text-muted-foreground">
                      <span className="font-medium text-brand">
                        Why it matters:{" "}
                      </span>
                      {finding.whyItMatters}
                    </p>
                  </div>
                </Spotlight>
              ))}
            </div>

            {currentTrackFigure ? (
              <div className="mt-6 overflow-hidden rounded-2xl border border-border bg-card/70 p-4 sm:p-5">
                {activeTrackFigures.length > 1 ? (
                  <div
                    className="mb-4 flex flex-wrap gap-2"
                    role="group"
                    aria-label={`Choose plot for ${activeTrack.label}`}
                  >
                    {activeTrackFigures.map((fig, index) => {
                      const active = index === trackFigureIndex;
                      return (
                        <button
                          key={fig.label}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setTrackFigureIndex(index)}
                          className={`rounded-full border px-3 py-1 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                            active
                              ? "border-brand/60 bg-brand/15 text-foreground"
                              : "border-white/12 bg-plate text-muted-foreground hover:border-white/25 hover:text-foreground"
                          }`}
                        >
                          {fig.label}
                        </button>
                      );
                    })}
                  </div>
                ) : null}

                <div className="grid gap-5 md:grid-cols-12 md:items-center">
                  <div className="md:col-span-8">
                    <button
                      type="button"
                      onClick={() => setLightbox(currentTrackFigure)}
                      className="group relative block w-full overflow-hidden rounded-xl border border-white/10 bg-plate text-left transition-colors hover:border-white/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      aria-label={`Open full-size plot: ${currentTrackFigure.caption}`}
                    >
                      <img
                        src={currentTrackFigure.src}
                        alt={currentTrackFigure.alt}
                        className="max-h-80 w-full bg-plate object-contain p-1 transition-opacity duration-200 group-hover:opacity-95"
                        loading="lazy"
                      />
                      <span className="absolute right-3 bottom-3 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-background/85 px-3 py-1.5 text-xs text-foreground backdrop-blur-md">
                        <Expand className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>View full plot</span>
                      </span>
                    </button>
                  </div>
                  <div className="space-y-3 md:col-span-4">
                    <p className="text-sm font-medium leading-relaxed text-foreground">
                      {currentTrackFigure.caption}
                    </p>
                    <p className="text-xs leading-relaxed text-muted-foreground">
                      <span className="font-medium text-brand">
                        How to read it:{" "}
                      </span>
                      {currentTrackFigure.howToRead}
                    </p>
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        </section>

        {/* Section 3: Quick Guide to Terms, Publications & How It Works */}
        <section id="method" className="border-t border-border py-16 sm:py-20">
          <div className="max-w-2xl">
            <h2 className="text-2xl font-medium tracking-[-0.02em] text-foreground sm:text-3xl">
              Quick guide to terms &amp; how the observatory runs
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground sm:text-base">
              Four core space-science concepts translated into plain English,
              followed by the three-step archival pipeline behind every finding
              on this page.
            </p>
          </div>

          {/* 4-card plain-English glossary */}
          <dl className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {GLOSSARY_TERMS.map((entry) => (
              <div
                key={entry.term}
                className="rounded-xl border border-border bg-plate/80 p-5"
              >
                <dt className="font-display text-sm font-medium text-brand">
                  {entry.term}
                </dt>
                <dd className="mt-2 text-xs leading-relaxed text-muted-foreground">
                  {entry.plainMeaning}
                </dd>
              </div>
            ))}
          </dl>

          {/* 3-step workflow */}
          <ol className="mt-8 grid gap-6 md:grid-cols-3">
            {WORKFLOW_STEPS.map((step, index) => (
              <li
                key={step.title}
                className="rounded-xl border border-border bg-card/55 p-5"
              >
                <div className="font-mono text-xs text-telemetry">
                  Step {index + 1}
                </div>
                <h3 className="mt-2 text-lg font-medium text-foreground">
                  {step.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                  {step.body}
                </p>
              </li>
            ))}
          </ol>

          {/* Publications & manuscripts strip */}
          <div className="mt-8 grid gap-4 rounded-2xl border border-border bg-card/70 p-6 md:grid-cols-2">
            <div>
              <div className="text-xs font-medium text-brand">
                Published preprint
              </div>
              <h3 className="mt-1.5 text-base font-medium text-foreground">
                Paper I: Dust-obscured nuclear outbursts across 12,044
                galaxy-years
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                Covers CGCG 009-041, SDSS J112306.14+020254.8, and companion
                transient ZTF25aajznaa with full pixel-subtraction and 4-epoch
                VLASS proofs.
              </p>
              <a
                href={PAPER_I_DOI_URL}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex items-center gap-1.5 font-mono text-xs text-brand underline decoration-brand/35 underline-offset-4 transition-colors hover:text-foreground"
              >
                <span>doi.org/10.5281/zenodo.25516086</span>
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>

            <div className="border-t border-border pt-4 md:border-t-0 md:border-l md:pt-0 md:pl-6">
              <div className="text-xs font-medium text-telemetry">
                Published preprint · Paper II
              </div>
              <h3 className="mt-1.5 text-base font-medium text-foreground">
                Paper II: Complete 30-year radio census of 154 dust-obscured
                TDEs &amp; MirONGs
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                13-page manuscript, arXiv source, full 154-target catalogs, and
                two Astronomer&apos;s Telegram drafts (newborn jet J134849 and
                four buried TDE outflows), alongside ready-to-submit MPC/ALCDEF
                and ExoFOP packages.
              </p>
              <a
                href={PAPER_II_DOI_URL}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex items-center gap-1.5 font-mono text-xs text-telemetry underline decoration-telemetry/35 underline-offset-4 transition-colors hover:text-foreground"
              >
                <span>doi.org/10.5281/zenodo.25534371</span>
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-border">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 px-6 py-10 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-10">
          <div className="space-y-1.5">
            <div>
              Thomas L. Chen · Independent Archival Astrophysics Observatory ·{" "}
              <a
                href={ORCID_URL}
                target="_blank"
                rel="noreferrer"
                className="font-mono text-foreground/85 underline decoration-white/20 underline-offset-4 transition-colors hover:text-brand"
              >
                ORCID 0009-0003-6797-0618
              </a>{" "}
              ·{" "}
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="text-foreground/85 underline decoration-white/20 underline-offset-4 transition-colors hover:text-brand"
              >
                GitHub Source &amp; Catalogs
              </a>
            </div>
            <div>
              Public data archives: NASA TESS, NEOWISE-R, VLA VLASS, ASKAP RACS,
              LOFAR LoTSS, SDSS DR17, DESI Legacy, ESA Gaia DR3, NOIRLab DECam,
              ZTF, ExoFOP-TESS, JPL Horizons.
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span>UI components via 21st.dev:</span>
            {COMPONENT_CREDITS.map((credit) => (
              <a
                key={credit.name}
                href={credit.href}
                target="_blank"
                rel="noreferrer"
                className="text-foreground/80 underline decoration-white/20 underline-offset-4 transition-colors hover:text-brand"
              >
                {credit.name}
              </a>
            ))}
          </div>
        </div>
      </footer>

      {/* Accessible full-resolution plate lightbox */}
      {lightbox ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Diagnostic plate preview"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-md sm:p-8"
          onClick={() => setLightbox(null)}
        >
          <div
            className="relative max-h-[92vh] w-full max-w-5xl overflow-hidden rounded-2xl border border-white/15 bg-card p-4 sm:p-5"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 pb-3">
              <div className="space-y-1">
                <p className="text-sm font-medium text-foreground">
                  {lightbox.caption}
                </p>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  <span className="font-medium text-brand">
                    How to read this chart:{" "}
                  </span>
                  {lightbox.howToRead}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                aria-label="Close plate preview"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-white/15 bg-plate text-foreground transition hover:border-white/35 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <div className="max-h-[75vh] overflow-auto rounded-lg bg-background">
              <img
                src={lightbox.src}
                alt={lightbox.alt}
                className="mx-auto max-h-[73vh] w-auto object-contain"
              />
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
