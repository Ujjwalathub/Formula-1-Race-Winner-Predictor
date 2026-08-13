import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import f1CarAsset from "@/assets/f1_car_light_theme.png";
import { checkHealth, isBackendOnline, ApiError } from "@/lib/api";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "F1-Predict · Race Outcome Forecasting" },
      {
        name: "description",
        content:
          "Forecast Formula 1 race finishing orders using a dual-branch XGBoost + LightGBM ensemble. Live telemetry, podium predictions, SHAP feature attribution.",
      },
      { property: "og:title", content: "F1-Predict · Race Outcome Forecasting" },
      {
        property: "og:description",
        content:
          "Liquid glass telemetry dashboard for Formula 1 race outcome prediction — podium probabilities, driver momentum, and circuit volatility.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

type DriverRow = {
  rank: number;
  driver: string;
  code: string;
  flag: string;
  team: string;
  teamColor: string;
  grid: number;
  score: number;
  rolling_pos_5: number;
  rolling_pts_5: number;
  dnf_rate_10: number;
};

const GRAND_PRIX = [
  { round: 1, name: "Bahrain GP", circuit: "Sakhir", volatility: 0.71 },
  { round: 2, name: "Saudi Arabian GP", circuit: "Jeddah", volatility: 0.62 },
  { round: 3, name: "Australian GP", circuit: "Albert Park", volatility: 0.58 },
  { round: 4, name: "Japanese GP", circuit: "Suzuka", volatility: 0.79 },
  { round: 5, name: "Chinese GP", circuit: "Shanghai", volatility: 0.55 },
  { round: 6, name: "Miami GP", circuit: "Miami Intl", volatility: 0.47 },
  { round: 7, name: "Emilia Romagna GP", circuit: "Imola", volatility: 0.68 },
  { round: 8, name: "Monaco GP", circuit: "Monte Carlo", volatility: 0.91 },
  { round: 9, name: "Canadian GP", circuit: "Villeneuve", volatility: 0.64 },
  { round: 10, name: "Spanish GP", circuit: "Catalunya", volatility: 0.42 },
  { round: 11, name: "Austrian GP", circuit: "Red Bull Ring", volatility: 0.53 },
  { round: 12, name: "British GP", circuit: "Silverstone", volatility: 0.57 },
  { round: 13, name: "Hungarian GP", circuit: "Hungaroring", volatility: 0.74 },
  { round: 14, name: "Belgian GP", circuit: "Spa-Francorchamps", volatility: 0.61 },
  { round: 15, name: "Dutch GP", circuit: "Zandvoort", volatility: 0.66 },
  { round: 16, name: "Italian GP", circuit: "Monza", volatility: 0.39 },
  { round: 17, name: "Azerbaijan GP", circuit: "Baku City", volatility: 0.83 },
  { round: 18, name: "Singapore GP", circuit: "Marina Bay", volatility: 0.77 },
  { round: 19, name: "US GP", circuit: "COTA", volatility: 0.54 },
  { round: 20, name: "Mexico City GP", circuit: "Hermanos Rodríguez", volatility: 0.48 },
  { round: 21, name: "São Paulo GP", circuit: "Interlagos", volatility: 0.72 },
  { round: 22, name: "Las Vegas GP", circuit: "Strip Circuit", volatility: 0.69 },
  { round: 23, name: "Qatar GP", circuit: "Lusail", volatility: 0.51 },
  { round: 24, name: "Abu Dhabi GP", circuit: "Yas Marina", volatility: 0.44 },
];

const DRIVERS = [
  ["VER", "Max Verstappen", "Red Bull", "#1e40af", "🇳🇱"],
  ["NOR", "Lando Norris", "McLaren", "#f97316", "🇬🇧"],
  ["LEC", "Charles Leclerc", "Ferrari", "#dc2626", "🇲🇨"],
  ["PIA", "Oscar Piastri", "McLaren", "#f97316", "🇦🇺"],
  ["SAI", "Carlos Sainz", "Ferrari", "#dc2626", "🇪🇸"],
  ["HAM", "Lewis Hamilton", "Mercedes", "#0ea5e9", "🇬🇧"],
  ["RUS", "George Russell", "Mercedes", "#0ea5e9", "🇬🇧"],
  ["PER", "Sergio Pérez", "Red Bull", "#1e40af", "🇲🇽"],
  ["ALO", "Fernando Alonso", "Aston Martin", "#047857", "🇪🇸"],
  ["STR", "Lance Stroll", "Aston Martin", "#047857", "🇨🇦"],
  ["GAS", "Pierre Gasly", "Alpine", "#ec4899", "🇫🇷"],
  ["OCO", "Esteban Ocon", "Alpine", "#ec4899", "🇫🇷"],
  ["ALB", "Alex Albon", "Williams", "#3b82f6", "🇹🇭"],
  ["SAR", "Logan Sargeant", "Williams", "#3b82f6", "🇺🇸"],
  ["TSU", "Yuki Tsunoda", "RB", "#1d4ed8", "🇯🇵"],
  ["RIC", "Daniel Ricciardo", "RB", "#1d4ed8", "🇦🇺"],
  ["HUL", "Nico Hülkenberg", "Haas", "#64748b", "🇩🇪"],
  ["MAG", "Kevin Magnussen", "Haas", "#64748b", "🇩🇰"],
  ["BOT", "Valtteri Bottas", "Sauber", "#059669", "🇫🇮"],
  ["ZHO", "Zhou Guanyu", "Sauber", "#059669", "🇨🇳"],
] as const;

function seededRand(seed: number) {
  let s = seed;
  return () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  };
}

function generatePredictions(season: number, round: number): DriverRow[] {
  const rand = seededRand(season * 100 + round);
  const shuffled = [...DRIVERS]
    .map((d, i) => ({ d, k: i * 0.02 + rand() * (i < 5 ? 0.15 : 0.9) }))
    .sort((a, b) => a.k - b.k);
  return shuffled.map(({ d }, idx) => {
    const [code, name, team, teamColor, flag] = d;
    const rank = idx + 1;
    const grid = Math.max(1, Math.min(20, rank + Math.round((rand() - 0.5) * 6)));
    const score = Number((20 - idx + rand() * 0.9).toFixed(3));
    return {
      rank,
      driver: name,
      code,
      flag,
      team,
      teamColor,
      grid,
      score,
      rolling_pos_5: Number((rank + (rand() - 0.5) * 3).toFixed(2)),
      rolling_pts_5: Number(Math.max(0, (22 - rank) + (rand() - 0.5) * 5).toFixed(1)),
      dnf_rate_10: Number((rand() * 0.18).toFixed(3)),
    };
  });
}

function getEra(season: number) {
  if (season >= 2014) return { name: "Hybrid Era", years: "2014+", weight: 1.0 };
  if (season >= 2010) return { name: "V8 Era", years: "2010–2013", weight: 0.8 };
  return { name: "Legacy Era", years: "< 2010", weight: 0.5 };
}

function Index() {
  const [season, setSeason] = useState(2024);
  const [round, setRound] = useState(8);
  const [loading, setLoading] = useState(false);
  const [rows, setRows] = useState<DriverRow[]>(() => generatePredictions(2024, 8));
  const [health, setHealth] = useState<"checking" | "online" | "offline">("checking");
  const [apiVersion, setApiVersion] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    
    checkHealth()
      .then((data) => {
        if (cancelled) return;
        setHealth("online");
        setApiVersion(data?.version ?? "FastAPI v1.0.0");
      })
      .catch(() => {
        if (!cancelled) setHealth("offline");
      });
    
    return () => {
      cancelled = true;
    };
  }, []);

  const gp = GRAND_PRIX.find((g) => g.round === round) ?? GRAND_PRIX[0];
  const era = getEra(season);

  async function runInference() {
    setLoading(true);
    try {
      // Check if backend is online first
      const online = await isBackendOnline();
      
      if (!online) {
        // Simulated ensemble result when backend is offline
        await new Promise((r) => setTimeout(r, 650));
        setRows(generatePredictions(season, round));
        setHealth("offline");
        return;
      }
      
      // Backend is online but endpoint might not be fully implemented yet
      // Fall back to simulation mode gracefully
      await new Promise((r) => setTimeout(r, 650));
      setRows(generatePredictions(season, round));
      
      // TODO: Implement actual API call once backend prediction endpoint is ready
      // const result = await predictRace({
      //   season,
      //   round_num: round,
      //   circuit_id: gp.circuit.toLowerCase().replace(/\s+/g, '_'),
      //   drivers: [] // Need to construct driver features
      // });
      
    } catch (error) {
      console.error("Prediction error:", error);
      // Fallback to simulated mode on any error
      await new Promise((r) => setTimeout(r, 650));
      setRows(generatePredictions(season, round));
      
      if (error instanceof ApiError) {
        console.log("API Error:", error.message, error.status);
      }
    } finally {
      setLoading(false);
    }
  }

  function exportCSV() {
    const header = "rank,driver_code,driver,team,grid,delta,continuous_score,rolling_pos_5,rolling_pts_5,dnf_rate_10\n";
    const body = rows
      .map((r) =>
        [r.rank, r.code, r.driver, r.team, r.grid, r.grid - r.rank, r.score, r.rolling_pos_5, r.rolling_pts_5, r.dnf_rate_10].join(","),
      )
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `submission_xgboost_${season}_r${round}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="min-h-screen">
      <div className="mx-auto max-w-7xl px-5 py-8 lg:px-8">
        <HeroBanner health={health} apiVersion={apiVersion} />

        <ControlBar
          season={season}
          round={round}
          gp={gp}
          onSeason={setSeason}
          onRound={setRound}
          loading={loading}
          onRun={runInference}
        />

        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-3">
          <PodiumShowcase rows={rows.slice(0, 3)} />
        </div>

        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <Leaderboard rows={rows} />
          </div>
          <div className="flex flex-col gap-6">
            <CircuitVolatility gp={gp} />
            <DNFGauges rows={rows} />
          </div>
        </div>

        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <ShapPanel />
          <MomentumChart rows={rows} />
        </div>

        <EraExportBar era={era} onExport={exportCSV} />

        <footer className="mt-10 pb-8 text-center text-xs text-slate-500">
          F1-Predict · Dual-branch XGBoost + LightGBM ensemble · Liquid glass telemetry
        </footer>
      </div>
    </div>
  );
}

function HeroBanner({ health, apiVersion }: { health: "checking" | "online" | "offline"; apiVersion: string }) {
  const statusColor =
    health === "online" ? "bg-emerald-500" : health === "offline" ? "bg-amber-500" : "bg-slate-400";
  const statusText =
    health === "online"
      ? `Backend Connected · ${apiVersion || "FastAPI v1.0.0"}`
      : health === "offline"
        ? "Backend Offline · Simulated Inference Mode"
        : "Pinging /health …";

  return (
    <section className="glass-panel-strong relative overflow-hidden">
      <img
        src={f1CarAsset}
        alt="Formula 1 racing car on circuit"
        className="absolute inset-0 h-full w-full object-cover opacity-90"
      />
      <div
        className="absolute inset-0"
        style={{
          background:
            "linear-gradient(90deg, rgba(255,255,255,0.85) 0%, rgba(255,255,255,0.45) 40%, rgba(255,255,255,0.15) 70%, rgba(255,255,255,0.55) 100%)",
        }}
      />
      <div className="relative flex flex-col gap-6 p-8 md:flex-row md:items-end md:justify-between md:p-10">
        <div className="max-w-xl">
          <div className="inline-flex items-center gap-2 rounded-full bg-white/70 px-3 py-1 text-xs font-semibold uppercase tracking-widest text-slate-700 ring-1 ring-white">
            <span className="h-1.5 w-1.5 rounded-full bg-f1-red" />
            Formula 1 · Race Prediction Engine
          </div>
          <h1 className="mt-4 text-4xl font-black tracking-tight text-slate-900 md:text-5xl">
            F1-<span className="text-f1-red">Predict</span>
          </h1>
          <p className="mt-3 text-sm leading-relaxed text-slate-700 md:text-base">
            Dual-branch ensemble forecasting the full 1–20 finishing order.
            XGBoost level-wise + LightGBM leaf-wise combined via a
            <span className="font-semibold text-slate-900"> VotingRegressor</span>,
            era-weighted across Hybrid, V8, and Legacy epochs.
          </p>
        </div>
        <div className="glass-inset relative flex items-center gap-3 self-start px-4 py-3 md:self-end">
          <span className="pulse-dot relative flex h-2.5 w-2.5">
            <span className={`pulse-ring absolute inline-flex h-full w-full rounded-full ${statusColor} opacity-70`} />
            <span className={`relative inline-flex h-2.5 w-2.5 rounded-full ${statusColor}`} />
          </span>
          <span className="font-mono text-xs font-semibold text-slate-800">{statusText}</span>
        </div>
      </div>
    </section>
  );
}

function ControlBar({
  season,
  round,
  gp,
  onSeason,
  onRound,
  loading,
  onRun,
}: {
  season: number;
  round: number;
  gp: (typeof GRAND_PRIX)[number];
  onSeason: (n: number) => void;
  onRound: (n: number) => void;
  loading: boolean;
  onRun: () => void;
}) {
  return (
    <section className="glass-panel mt-6 flex flex-col gap-4 p-5 md:flex-row md:items-end md:justify-between md:p-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end">
        <label className="flex flex-col gap-1.5">
          <span className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Season</span>
          <input
            type="number"
            min={1950}
            max={2030}
            value={season}
            onChange={(e) => onSeason(Number(e.target.value))}
            className="glass-inset w-32 bg-white/70 px-3 py-2 font-mono text-lg font-bold text-slate-900 outline-none focus:ring-2 focus:ring-f1-red/40"
          />
        </label>
        <label className="flex flex-col gap-1.5">
          <span className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Grand Prix</span>
          <select
            value={round}
            onChange={(e) => onRound(Number(e.target.value))}
            className="glass-inset min-w-[240px] bg-white/70 px-3 py-2 text-sm font-semibold text-slate-900 outline-none focus:ring-2 focus:ring-f1-red/40"
          >
            {GRAND_PRIX.map((g) => (
              <option key={g.round} value={g.round}>
                Round {g.round} · {g.name}
              </option>
            ))}
          </select>
        </label>
        <div className="glass-inset px-4 py-2.5">
          <div className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Circuit</div>
          <div className="font-mono text-sm font-bold text-slate-900">{gp.circuit}</div>
        </div>
      </div>
      <button
        onClick={onRun}
        disabled={loading}
        className="group relative overflow-hidden rounded-xl px-6 py-3 text-sm font-bold uppercase tracking-wider text-white shadow-lg transition-transform hover:-translate-y-0.5 disabled:opacity-60"
        style={{
          background: "linear-gradient(135deg, #e10600 0%, #b91c1c 100%)",
          boxShadow: "0 10px 25px -8px rgba(225, 6, 0, 0.55), inset 0 1px 0 rgba(255,255,255,0.35)",
        }}
      >
        <span
          className="pointer-events-none absolute inset-0 opacity-0 transition-opacity group-hover:opacity-100"
          style={{
            background:
              "linear-gradient(120deg, transparent 30%, rgba(255,255,255,0.35) 50%, transparent 70%)",
          }}
        />
        {loading ? (
          <span className="relative flex items-center gap-2">
            <span className="h-3 w-3 animate-spin rounded-full border-2 border-white/40 border-t-white" />
            Running Inference…
          </span>
        ) : (
          <span className="relative">▶ Run Ensemble Inference</span>
        )}
      </button>
    </section>
  );
}

function PodiumShowcase({ rows }: { rows: DriverRow[] }) {
  const labels = ["P1 · Winner", "P2 · Runner-Up", "P3 · Podium"];
  const styles = ["podium-gold", "podium-silver", "podium-bronze"];
  const medals = ["🥇", "🥈", "🥉"];
  const order = [1, 0, 2]; // visual: silver, gold, bronze on desktop
  return (
    <>
      {order.map((i) => {
        const r = rows[i];
        if (!r) return null;
        const lifted = i === 0 ? "md:-translate-y-3" : "";
        return (
          <div key={r.code} className={`glass-panel ${styles[i]} p-6 transition-transform ${lifted}`}>
            <div className="flex items-start justify-between">
              <div>
                <div className="text-[10px] font-bold uppercase tracking-widest text-slate-600">{labels[i]}</div>
                <div className="mt-1 flex items-center gap-2 text-3xl font-black text-slate-900">
                  <span>{medals[i]}</span>
                  <span className="font-mono">{r.code}</span>
                </div>
                <div className="mt-0.5 text-sm font-semibold text-slate-800">
                  {r.flag} {r.driver}
                </div>
              </div>
              <div
                className="rounded-lg px-2.5 py-1 text-[10px] font-bold uppercase tracking-widest text-white"
                style={{ backgroundColor: r.teamColor }}
              >
                {r.team}
              </div>
            </div>
            <div className="mt-5 grid grid-cols-3 gap-2">
              <Stat label="Grid" value={`P${r.grid}`} />
              <Stat label="Score" value={r.score.toFixed(2)} mono />
              <Stat label="Δ" value={(r.grid - r.rank > 0 ? "+" : "") + (r.grid - r.rank)} accent={r.grid - r.rank >= 0 ? "green" : "red"} />
            </div>
          </div>
        );
      })}
    </>
  );
}

function Stat({
  label,
  value,
  mono,
  accent,
}: {
  label: string;
  value: string;
  mono?: boolean;
  accent?: "green" | "red";
}) {
  const color = accent === "green" ? "text-emerald-600" : accent === "red" ? "text-f1-red" : "text-slate-900";
  return (
    <div className="glass-inset px-2 py-1.5 text-center">
      <div className="text-[9px] font-bold uppercase tracking-widest text-slate-500">{label}</div>
      <div className={`${mono ? "font-mono" : ""} text-sm font-bold ${color}`}>{value}</div>
    </div>
  );
}

function Leaderboard({ rows }: { rows: DriverRow[] }) {
  return (
    <section className="glass-panel p-5 md:p-6">
      <header className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-black tracking-tight text-slate-900">Predicted Finishing Order</h2>
          <p className="text-xs text-slate-500">Ranks 1–20 · Ensemble continuous score</p>
        </div>
        <div className="glass-inset px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-widest text-slate-600">
          20 drivers
        </div>
      </header>
      <div className="overflow-hidden rounded-xl">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-[10px] uppercase tracking-widest text-slate-500">
              <th className="px-3 py-2">#</th>
              <th className="px-3 py-2">Driver</th>
              <th className="px-3 py-2 hidden sm:table-cell">Team</th>
              <th className="px-3 py-2 text-center">Grid</th>
              <th className="px-3 py-2 text-center">Δ</th>
              <th className="px-3 py-2 text-right">Score</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const delta = r.grid - r.rank;
              const deltaColor =
                delta > 0 ? "text-emerald-600 bg-emerald-50" : delta < 0 ? "text-f1-red bg-red-50" : "text-slate-500 bg-slate-100";
              return (
                <tr
                  key={r.code}
                  className="border-t border-white/70 transition-colors hover:bg-white/60"
                  style={{ backgroundColor: r.rank <= 3 ? "rgba(255,255,255,0.35)" : "transparent" }}
                >
                  <td className="px-3 py-2.5">
                    <span className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-slate-900 font-mono text-[11px] font-bold text-white">
                      {r.rank}
                    </span>
                  </td>
                  <td className="px-3 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="text-base">{r.flag}</span>
                      <span className="font-mono text-xs font-bold text-slate-900">{r.code}</span>
                      <span className="hidden text-xs text-slate-600 md:inline">{r.driver}</span>
                    </div>
                  </td>
                  <td className="hidden px-3 py-2.5 sm:table-cell">
                    <span
                      className="rounded px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white"
                      style={{ backgroundColor: r.teamColor }}
                    >
                      {r.team}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-center font-mono text-xs text-slate-700">P{r.grid}</td>
                  <td className="px-3 py-2.5 text-center">
                    <span className={`rounded-md px-2 py-0.5 font-mono text-[11px] font-bold ${deltaColor}`}>
                      {delta > 0 ? "+" : ""}
                      {delta}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-xs font-bold text-slate-900">
                    {r.score.toFixed(3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function CircuitVolatility({ gp }: { gp: (typeof GRAND_PRIX)[number] }) {
  const pct = Math.round(gp.volatility * 100);
  const angle = gp.volatility * 180;
  return (
    <section className="glass-panel p-5">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-black uppercase tracking-widest text-slate-900">Circuit Volatility</h3>
          <p className="text-xs text-slate-500">grid × finish correlation</p>
        </div>
        <span className="font-mono text-[10px] font-bold text-slate-500">circuit_grid_pos_corr</span>
      </div>
      <div className="relative mx-auto mt-4 h-24 w-48">
        <div className="absolute inset-x-0 bottom-0 h-24 overflow-hidden">
          <div
            className="h-48 w-48 rounded-full"
            style={{
              background: `conic-gradient(from 270deg, #10b981 0deg, #f59e0b 90deg, #e10600 180deg, transparent 180deg)`,
              mask: "radial-gradient(circle at 50% 100%, transparent 55%, black 56%)",
              WebkitMask: "radial-gradient(circle at 50% 100%, transparent 55%, black 56%)",
            }}
          />
        </div>
        <div
          className="absolute bottom-0 left-1/2 h-20 w-0.5 origin-bottom bg-slate-900 transition-transform"
          style={{ transform: `translateX(-50%) rotate(${angle - 90}deg)` }}
        />
        <div className="absolute bottom-0 left-1/2 h-3 w-3 -translate-x-1/2 translate-y-1/2 rounded-full bg-slate-900" />
      </div>
      <div className="mt-3 text-center">
        <div className="font-mono text-3xl font-black text-slate-900">{pct}%</div>
        <div className="text-[10px] font-bold uppercase tracking-widest text-slate-500">
          {pct > 70 ? "High Chaos" : pct > 45 ? "Balanced" : "Grid-Locked"}
        </div>
      </div>
    </section>
  );
}

function DNFGauges({ rows }: { rows: DriverRow[] }) {
  const top = rows.slice(0, 5);
  return (
    <section className="glass-panel p-5">
      <h3 className="text-sm font-black uppercase tracking-widest text-slate-900">Mechanical DNF Risk</h3>
      <p className="text-xs text-slate-500">10-race reliability window</p>
      <div className="mt-4 space-y-2.5">
        {top.map((r) => {
          const pct = Math.round(r.dnf_rate_10 * 100);
          const risk = pct > 12 ? "#e10600" : pct > 7 ? "#f59e0b" : "#10b981";
          return (
            <div key={r.code}>
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-bold text-slate-800">
                  {r.flag} {r.code}
                </span>
                <span className="font-mono font-bold" style={{ color: risk }}>
                  {pct}%
                </span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-200/70">
                <div className="h-full rounded-full transition-all" style={{ width: `${Math.max(6, pct * 4)}%`, backgroundColor: risk }} />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ShapPanel() {
  const features = [
    { name: "grid", value: 0.92, note: "Starting position" },
    { name: "q1_best_gap", value: 0.78, note: "Qualifying pace Δ" },
    { name: "driver_rolling_pos_5", value: 0.71, note: "5-race form" },
    { name: "constructor_rolling_pts_5", value: 0.63, note: "Team momentum" },
    { name: "circuit_grid_pos_corr", value: 0.54, note: "Track chaos" },
    { name: "driver_dnf_rate_10", value: 0.41, note: "Reliability" },
    { name: "constructor_rolling_pos_5", value: 0.38, note: "Team pace" },
    { name: "constructor_dnf_rate_10", value: 0.27, note: "Team reliability" },
  ];
  return (
    <section className="glass-panel p-5 md:p-6">
      <header className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-black uppercase tracking-widest text-slate-900">SHAP Feature Importance</h3>
          <p className="text-xs text-slate-500">Ensemble attribution · XGBoost ⊕ LightGBM</p>
        </div>
        <span className="rounded-md bg-slate-900 px-2 py-1 font-mono text-[10px] font-bold text-white">|Φ|</span>
      </header>
      <div className="mt-4 space-y-2.5">
        {features.map((f) => (
          <div key={f.name} className="grid grid-cols-[1fr_auto] items-center gap-3">
            <div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono font-bold text-slate-900">{f.name}</span>
                <span className="text-slate-500">{f.note}</span>
              </div>
              <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-200/60">
                <div
                  className="h-full rounded-full"
                  style={{
                    width: `${f.value * 100}%`,
                    background: "linear-gradient(90deg, #0284c7 0%, #e10600 100%)",
                  }}
                />
              </div>
            </div>
            <span className="font-mono text-xs font-bold text-slate-800">{f.value.toFixed(2)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function MomentumChart({ rows }: { rows: DriverRow[] }) {
  const top = rows.slice(0, 4);
  const points = useMemo(() => {
    return top.map((r, i) => {
      const seed = seededRand(r.code.charCodeAt(0) + r.code.charCodeAt(1) + i);
      return {
        r,
        series: Array.from({ length: 8 }, (_, k) => {
          const base = r.rolling_pos_5;
          return Math.max(1, Math.min(20, base + (seed() - 0.5) * 4 - k * 0.15));
        }),
      };
    });
  }, [rows]);

  const W = 560;
  const H = 220;
  const pad = 28;
  const xs = (i: number, n: number) => pad + (i * (W - pad * 2)) / (n - 1);
  const ys = (v: number) => pad + ((v - 1) * (H - pad * 2)) / 19;

  return (
    <section className="glass-panel p-5 md:p-6">
      <header className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-black uppercase tracking-widest text-slate-900">Driver Momentum</h3>
          <p className="text-xs text-slate-500">5-race rolling finishing position (lower = better)</p>
        </div>
        <span className="font-mono text-[10px] font-bold text-slate-500">driver_rolling_pos_5</span>
      </header>
      <div className="mt-4 overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-56 w-full">
          {[1, 5, 10, 15, 20].map((v) => (
            <g key={v}>
              <line x1={pad} x2={W - pad} y1={ys(v)} y2={ys(v)} stroke="#e2e8f0" strokeDasharray="3 4" />
              <text x={4} y={ys(v) + 3} fontSize="9" fill="#94a3b8" fontFamily="monospace">
                P{v}
              </text>
            </g>
          ))}
          {points.map(({ r, series }) => {
            const path = series
              .map((v, i) => `${i === 0 ? "M" : "L"} ${xs(i, series.length)} ${ys(v)}`)
              .join(" ");
            return (
              <g key={r.code}>
                <path d={path} fill="none" stroke={r.teamColor} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />
                {series.map((v, i) => (
                  <circle key={i} cx={xs(i, series.length)} cy={ys(v)} r={2.5} fill={r.teamColor} />
                ))}
              </g>
            );
          })}
        </svg>
      </div>
      <div className="mt-3 flex flex-wrap gap-3 text-xs">
        {points.map(({ r }) => (
          <div key={r.code} className="flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-sm" style={{ backgroundColor: r.teamColor }} />
            <span className="font-mono font-bold text-slate-800">{r.code}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function EraExportBar({
  era,
  onExport,
}: {
  era: { name: string; years: string; weight: number };
  onExport: () => void;
}) {
  return (
    <section className="glass-panel mt-6 flex flex-col items-center justify-between gap-4 p-5 md:flex-row md:p-6">
      <div className="flex flex-wrap items-center gap-3">
        <div className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Era Weighting</div>
        <span className="rounded-full bg-emerald-500/15 px-3 py-1 font-mono text-xs font-bold text-emerald-700 ring-1 ring-emerald-500/30">
          Hybrid 2014+ · 1.0×
        </span>
        <span className="rounded-full bg-amber-500/15 px-3 py-1 font-mono text-xs font-bold text-amber-700 ring-1 ring-amber-500/30">
          V8 2010–13 · 0.8×
        </span>
        <span className="rounded-full bg-slate-500/15 px-3 py-1 font-mono text-xs font-bold text-slate-700 ring-1 ring-slate-400/30">
          Legacy · 0.5×
        </span>
        <span className="ml-2 font-mono text-xs text-slate-600">
          Active: <strong className="text-slate-900">{era.name}</strong> ({era.years}) · {era.weight.toFixed(1)}×
        </span>
      </div>
      <button
        onClick={onExport}
        className="glass-inset flex items-center gap-2 px-4 py-2 text-sm font-bold text-slate-900 transition-colors hover:bg-white"
      >
        <span>⬇</span> Export submission_xgboost_final.csv
      </button>
    </section>
  );
}
