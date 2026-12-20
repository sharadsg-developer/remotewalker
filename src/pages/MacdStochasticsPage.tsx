import { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw, TrendingUp, Activity } from 'lucide-react';

interface ScanRow {
  symbol: string;
  weeklyMacd: number;
  weeklyMacdSignal: number;
  dailyStochK: number;
  dailyStochD: number;
  weeklyMacdPositive: boolean;
  dailyStochPositive: boolean;
  lastDailyCandle: string;
}
interface ScanResponse {
  scanner: string;
  tableName: string;
  universe?: string;
  criteria?: string[];
  jobId?: string | null;
  status: 'idle' | 'running' | 'completed' | 'failed';
  progressPct: number;
  scanned: number;
  total: number;
  matched: number;
  failed: number;
  results: ScanRow[];
  errors: { symbol: string; message: string }[];
  message: string;
}

interface Props { fastApiUrl: string; }

export function MacdStochasticsPage({ fastApiUrl }: Props) {
  const [data, setData] = useState<ScanResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const busy = useRef(false);
  const baseUrl = fastApiUrl.trim().replace(/\/+$/, '');

  const refresh = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      const response = await fetch(`${baseUrl}/scanner/macd-stochastics`, { cache: 'no-store' });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || `Scanner request failed (${response.status})`);
      setData(payload as ScanResponse);
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load scanner.');
    } finally {
      busy.current = false;
      setLoading(false);
    }
  }, [baseUrl]);

  const startScan = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch(`${baseUrl}/scanner/macd-stochastics/start`, { method: 'POST' });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || `Unable to start scan (${response.status})`);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start scanner.');
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      if (data?.status !== 'completed' && data?.status !== 'failed') void refresh();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refresh, data?.status]);

  const running = data?.status === 'running';
  const results = data?.results ?? [];

  return (
    <div className="space-y-5">
      <section className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-blue-300 text-xs font-medium uppercase tracking-wide">
              <Activity className="w-4 h-4" /> Technical Stock Scanner
            </div>
            <h1 className="text-xl font-semibold text-slate-100 mt-2">MACD &amp; Stochastics Scanner</h1>
            <p className="text-sm text-slate-400 mt-1">Uptrend stocks · NSE F&amp;O stock universe (maximum 220 symbols)</p>
          </div>
          <button type="button" onClick={startScan} disabled={running || loading}
            className="inline-flex items-center gap-2 rounded-md bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2 text-xs font-medium text-white">
            <RefreshCw className={`w-3.5 h-3.5 ${loading || running ? 'animate-spin' : ''}`} />
            {running ? 'Scanning…' : 'Run Scanner'}
          </button>
        </div>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-5">
          {[
            ['Stocks scanned', `${data?.scanned ?? 0} / ${data?.total ?? 220}`],
            ['Uptrend matches', String(data?.matched ?? 0)],
            ['Data errors', String(data?.failed ?? 0)],
            ['Progress', `${data?.progressPct ?? 0}%`],
          ].map(([label, value]) => (
            <div key={label} className="bg-[#090C12] border border-[#1F2A3C] rounded-md p-3">
              <div className="text-[11px] text-slate-500">{label}</div>
              <div className="text-lg font-semibold font-mono text-slate-100 mt-1">{value}</div>
            </div>
          ))}
        </div>
        <div className="h-1.5 rounded-full bg-[#1A2233] mt-4 overflow-hidden">
          <div className="h-full bg-blue-500 transition-all" style={{ width: `${data?.progressPct ?? 0}%` }} />
        </div>
        <p className="text-xs text-slate-400 mt-3">{data?.message ?? 'Connecting to FastAPI scanner…'}</p>
        {error && <p className="text-xs text-red-300 mt-2">{error}</p>}
      </section>

      <section className="bg-[#10151F] border border-[#1F2A3C] rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-[#1F2A3C] flex items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2"><TrendingUp className="w-4 h-4 text-emerald-400" /> Uptrend stocks</h2>
            <p className="text-[11px] text-slate-500 mt-1">Weekly MACD(12,26,9) &gt; 0 · Daily Stochastic(14,3,3) %K and %D &gt; 0</p>
          </div>
          <span className="text-xs text-slate-400">{results.length} stocks</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#090C12] text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">#</th>
                <th className="px-3 py-3 font-medium">Symbol</th>
                <th className="px-3 py-3 font-medium text-right">Weekly MACD</th>
                <th className="px-3 py-3 font-medium text-right">MACD Signal</th>
                <th className="px-3 py-3 font-medium text-right">Daily Stoch %K</th>
                <th className="px-3 py-3 font-medium text-right">Daily Stoch %D</th>
                <th className="px-4 py-3 font-medium text-right">Latest daily candle</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2A3C]/70">
              {results.map((row, index) => (
                <tr key={row.symbol} className="hover:bg-[#141B27]">
                  <td className="px-4 py-3 text-slate-500 font-mono">{index + 1}</td>
                  <td className="px-3 py-3 font-semibold text-slate-100">{row.symbol}</td>
                  <td className="px-3 py-3 text-right font-mono text-emerald-300">{row.weeklyMacd.toFixed(4)}</td>
                  <td className="px-3 py-3 text-right font-mono text-slate-300">{row.weeklyMacdSignal.toFixed(4)}</td>
                  <td className="px-3 py-3 text-right font-mono text-emerald-300">{row.dailyStochK.toFixed(2)}</td>
                  <td className="px-3 py-3 text-right font-mono text-emerald-300">{row.dailyStochD.toFixed(2)}</td>
                  <td className="px-4 py-3 text-right text-slate-400">{row.lastDailyCandle}</td>
                </tr>
              ))}
              {!results.length && (
                <tr><td colSpan={7} className="px-4 py-10 text-center text-slate-500">
                  {running ? 'Scanning stocks. Results will appear as symbols are processed…' : data?.status === 'completed' ? 'Scan completed. No stocks met both positive-indicator conditions.' : 'Run the scanner to fetch the latest results.'}
                </td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
      {data?.errors?.length ? (
        <section className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-4">
          <h3 className="text-xs font-semibold text-slate-200">Recent FYERS data errors</h3>
          <div className="mt-2 space-y-1 max-h-40 overflow-auto">
            {data.errors.map((item, i) => <p key={`${item.symbol}-${i}`} className="text-[11px] text-amber-300">{item.symbol}: {item.message}</p>)}
          </div>
        </section>
      ) : null}
    </div>
  );
}
