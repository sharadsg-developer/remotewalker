import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Layers,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { StockSearchSelect } from '../components/StockSearchSelect';
import type {
  ConditionStatus,
  DateConfig,
  IronCondorAiReport,
  IronCondorCondition,
  IronCondorMetricsSnapshot,
  OrderRecord,
  OrderRequest,
} from '../types/trading';
import {
  buildIronCondorPayoffCurve,
  formatCurrencyINR,
} from '../utils/tradingUtils';
import {
  evaluateIronCondorWithAI,
  fetchIronCondorSnapshotFromFastApi,
  placeBasketViaFastApi,
} from '../services/fastApiClient';

interface IronCondorPageProps {
  selectedSymbol: string;
  onSelectSymbol: (symbol: string) => void;
  dateConfig: DateConfig;
  fastApiUrl: string;
  onAddOrder: (order: OrderRecord) => void;
}

type CategoryFilter = 'All' | IronCondorCondition['category'];

const CATEGORY_TABS: CategoryFilter[] = [
  'All',
  'Market',
  'Volatility',
  'Trend & Range',
  'Options Flow',
  'Events & Seasonality',
];

export function IronCondorPage({
  selectedSymbol,
  onSelectSymbol,
  dateConfig,
  fastApiUrl,
  onAddOrder,
}: IronCondorPageProps) {
  const [snapshot, setSnapshot] = useState<IronCondorMetricsSnapshot | null>(null);
  const [loadingSnapshot, setLoadingSnapshot] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>('All');
  const [aiReport, setAiReport] = useState<IronCondorAiReport | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [deployModalOpen, setDeployModalOpen] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [deployMessage, setDeployMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const loadSnapshot = useCallback(
    async (symbol: string) => {
      if (!symbol) return;
      setLoadingSnapshot(true);
      setSnapshotError(null);
      setAiReport(null);
      setAiError(null);
      setDeployMessage(null);
      try {
        const data = await fetchIronCondorSnapshotFromFastApi(
          fastApiUrl,
          symbol,
          dateConfig.tradingDate,
          dateConfig.monthlyExpiry,
          true
        );
        setSnapshot(data);
        if (data.aiReport) {
          setAiReport(data.aiReport);
        }
        if (data.aiError) {
          setAiError(data.aiError);
        }
      } catch (err) {
        setSnapshot(null);
        setSnapshotError(
          err instanceof Error ? err.message : 'Unable to fetch live Iron Condor metrics from FastAPI.'
        );
      } finally {
        setLoadingSnapshot(false);
      }
    },
    [fastApiUrl, dateConfig.tradingDate, dateConfig.monthlyExpiry]
  );

  useEffect(() => {
    loadSnapshot(selectedSymbol).catch(() => {});
  }, [selectedSymbol, loadSnapshot]);

  const mergedConditions = useMemo(() => {
    if (!snapshot) return [];
    if (!aiReport?.conditionOverrides?.length) return snapshot.conditions;
    const map = new Map(aiReport.conditionOverrides.map((o) => [o.id, o]));
    return snapshot.conditions.map((c) => {
      const ov = map.get(c.id);
      return ov ? { ...c, status: ov.status, rationale: ov.rationale } : c;
    });
  }, [snapshot, aiReport]);

  const filteredConditions =
    categoryFilter === 'All'
      ? mergedConditions
      : mergedConditions.filter((c) => c.category === categoryFilter);

  const counts = useMemo(() => {
    return mergedConditions.reduce(
      (acc, c) => {
        acc[c.status] += 1;
        return acc;
      },
      { pass: 0, caution: 0, fail: 0 }
    );
  }, [mergedConditions]);

  const pieData = [
    { name: 'Pass', value: counts.pass, color: '#10B981' },
    { name: 'Caution', value: counts.caution, color: '#F59E0B' },
    { name: 'Fail', value: counts.fail, color: '#EF4444' },
  ].filter((d) => d.value > 0);

  const payoffData = useMemo(
    () => (snapshot ? buildIronCondorPayoffCurve(snapshot.spotPrice, snapshot.legs, snapshot.lotSize) : []),
    [snapshot]
  );

  const handleRunAiEvaluation = async () => {
    if (!snapshot) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const report = await evaluateIronCondorWithAI(snapshot, fastApiUrl);
      setAiReport(report);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : 'Failed to run Gemini evaluation.');
    } finally {
      setAiLoading(false);
    }
  };

  const handleDeployBasket = async () => {
    if (!snapshot) return;
    setDeploying(true);
    setDeployMessage(null);
    const basketOrders: OrderRequest[] = snapshot.legs.map((leg) => ({
      symbol: leg.symbol,
      exchange: 'NFO',
      side: leg.action,
      orderType: 'LIMIT',
      product: 'MARGIN',
      qty: snapshot.lotSize,
      price: leg.premium,
      tag: 'Algo trading app - Iron Condor',
    }));

    try {
      const res = await placeBasketViaFastApi(fastApiUrl, basketOrders);
      basketOrders.forEach((o, idx) =>
        onAddOrder({
          ...o,
          orderId: `IC-${Date.now().toString().slice(-4)}-${idx + 1}`,
          status: 'PLACED',
          timestamp: new Date().toISOString(),
          message: res.message,
          source: 'fastapi',
        })
      );
      setDeployMessage({ type: 'ok', text: res.message });
      setDeployModalOpen(false);
    } catch (err) {
      setDeployMessage({
        type: 'err',
        text: err instanceof Error ? err.message : 'Basket deployment failed.',
      });
      setDeployModalOpen(false);
    } finally {
      setDeploying(false);
    }
  };

  const renderStatus = (status: ConditionStatus) => {
    if (status === 'pass') {
      return (
        <span className="inline-flex items-center gap-1 text-emerald-400 font-medium whitespace-nowrap">
          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
          Pass
        </span>
      );
    }
    if (status === 'caution') {
      return (
        <span className="inline-flex items-center gap-1 text-amber-400 font-medium whitespace-nowrap">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          Caution
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 text-red-400 font-medium whitespace-nowrap">
        <XCircle className="w-3.5 h-3.5 shrink-0" />
        Fail
      </span>
    );
  };

  const effectiveVerdict =
    aiReport?.verdict ??
    (counts.fail <= 1 && counts.pass >= 10
      ? 'FAVORABLE'
      : counts.fail <= 3
      ? 'SELECTIVE'
      : 'UNFAVORABLE');

  const bbStayProb = aiReport?.bbStayProbabilityPct ?? snapshot?.bbStayProbabilityPct ?? 0;

  return (
    <div className="space-y-6">
      {/* Page Title & Searchable 220 F&O Stock Selector */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Iron Condor Option Strategy
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            {snapshot ? (
              <>
                {snapshot.companyName}
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                Spot <span className="font-mono text-slate-200">₹{snapshot.spotPrice}</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                Monthly Expiry <span className="font-mono text-blue-300">{snapshot.expiryDate}</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                Lot Size <span className="font-mono text-slate-200">{snapshot.lotSize}</span>
              </>
            ) : (
              <>
                Symbol <span className="font-mono text-slate-200">{selectedSymbol}</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                Monthly Expiry <span className="font-mono text-blue-300">{dateConfig.monthlyExpiry}</span>
              </>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <StockSearchSelect
            value={selectedSymbol}
            onChange={(symbol) => onSelectSymbol(symbol)}
            placeholder="Type name or symbol (220 F&O)..."
            className="w-72"
            ariaLabel="Search and select Nifty derivatives stock"
          />

          <button
            type="button"
            onClick={() => loadSnapshot(selectedSymbol)}
            disabled={loadingSnapshot}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-200 bg-[#141B27] border border-[#1F2A3C] rounded-md hover:bg-[#1C2536] transition-colors disabled:opacity-50 whitespace-nowrap"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingSnapshot ? 'animate-spin' : ''}`} />
            <span>Fetch Live Data</span>
          </button>

          <button
            type="button"
            onClick={handleRunAiEvaluation}
            disabled={!snapshot || aiLoading}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-500 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>{aiLoading ? 'Analyzing 14 Rules…' : 'Run AI Evaluation'}</span>
          </button>
        </div>
      </div>

      {/* Loading / Error / Blank State — Never show dummy data */}
      {loadingSnapshot && (
        <div className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-12 text-center text-xs text-slate-400">
          Fetching live Fyers option chain, historical volatility, ATR, ADX, RSI, and Bollinger Bands for {selectedSymbol}...
        </div>
      )}

      {!loadingSnapshot && snapshotError && (
        <div className="bg-[#10151F] border border-red-500/40 rounded-lg p-6 text-xs text-red-300 flex items-start gap-3">
          <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-medium text-red-200">Unable to load live Iron Condor metrics</div>
            <div className="text-red-300/90">{snapshotError}</div>
          </div>
        </div>
      )}

      {!loadingSnapshot && snapshot && (
        <>
          {/* Executive Summary Row */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* 14-Condition Pie Chart */}
            <div className="lg:col-span-3 bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5 flex flex-col">
              <h2 className="text-sm font-semibold text-slate-100">14-Rule Evaluation Mix</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {counts.pass} Pass · {counts.caution} Caution · {counts.fail} Fail
              </p>

              <div className="h-[168px] w-full my-2">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={pieData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={44}
                      outerRadius={68}
                      paddingAngle={2}
                      stroke="#10151F"
                      strokeWidth={2}
                    >
                      {pieData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0B0F17',
                        borderColor: '#1F2A3C',
                        borderRadius: '6px',
                        fontSize: '12px',
                        color: '#F1F5F9',
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              </div>

              <div className="flex items-center justify-between text-xs pt-2 border-t border-[#1F2A3C]/70">
                <span className="text-slate-400">Rule Status</span>
                <span
                  className={`font-semibold ${
                    effectiveVerdict === 'FAVORABLE'
                      ? 'text-emerald-400'
                      : effectiveVerdict === 'SELECTIVE'
                      ? 'text-amber-300'
                      : 'text-red-400'
                  }`}
                >
                  {effectiveVerdict}
                </span>
              </div>
            </div>

            {/* AI Evaluation Narrative */}
            <div className="lg:col-span-5 bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5 flex flex-col justify-between gap-3">
              <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">AI Condition Verdict</h2>
                <span className="text-[11px] font-mono tabular-nums text-slate-500">
                  {snapshot.engineMeta?.quantComputeMs !== undefined &&
                    `Quant ${snapshot.engineMeta.quantComputeMs}ms`}
                  {aiReport?.llmComputeMs !== undefined &&
                    ` · LLM ${aiReport.llmComputeMs}ms`}
                  {aiReport?.engine === 'fastapi-python-gemini' ? ' (Python)' : ''}
                </span>
              </div>

                {aiError && (
                  <div className="mt-3 p-2.5 bg-red-950/40 border border-red-500/40 rounded-md text-xs text-red-300 flex items-start gap-2">
                    <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{aiError}</span>
                  </div>
                )}

                <p className="mt-2.5 text-sm font-medium text-slate-100">
                  {aiReport?.headline ??
                    `Run AI Evaluation to synthesize all 14 live conditions for ${snapshot.symbol}.`}
                </p>
                <p className="mt-2 text-xs text-slate-400 leading-relaxed">
                  {aiReport?.executiveSummary ??
                    `IV ${snapshot.iv}% · HV(10) ${snapshot.hv10}% · HV(30) ${snapshot.hv30}% · ATR(5) ${snapshot.atr5} vs ATR(20) ${snapshot.atr20} · ADX(14) ${snapshot.adx14}.`}
                </p>
              </div>

              {aiReport?.strikeGuidance && (
                <div className="p-3 bg-[#090C12] border border-[#1F2A3C] rounded-md text-xs text-slate-300">
                  <span className="text-slate-100 font-medium">Strike guidance: </span>
                  {aiReport.strikeGuidance}
                </div>
              )}

              {aiReport?.riskWarnings && aiReport.riskWarnings.length > 0 && (
                <ul className="space-y-1 text-[11px] text-amber-300/90 list-disc pl-4">
                  {aiReport.riskWarnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              )}
            </div>

            {/* Bollinger Band Range & Payoff Metrics */}
            <div className="lg:col-span-4 bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5 flex flex-col justify-between gap-4">
              <div>
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-100">Bollinger Band Range</h2>
                  <span className="text-xs font-mono tabular-nums text-emerald-400 font-semibold">
                    {bbStayProb}% stay chance
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-3 gap-2 text-center bg-[#090C12] border border-[#1F2A3C] rounded-md p-2.5">
                  <div>
                    <div className="text-[11px] text-slate-500">BB Lower</div>
                    <div className="text-xs font-mono tabular-nums text-slate-100 mt-0.5">{snapshot.bbLower}</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Middle</div>
                    <div className="text-xs font-mono tabular-nums text-blue-300 mt-0.5">{snapshot.bbMiddle}</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">BB Upper</div>
                    <div className="text-xs font-mono tabular-nums text-slate-100 mt-0.5">{snapshot.bbUpper}</div>
                  </div>
                </div>

                <div className="mt-3 h-2 w-full bg-[#090C12] rounded-full overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      bbStayProb >= 75 ? 'bg-emerald-500' : bbStayProb >= 60 ? 'bg-amber-400' : 'bg-red-500'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, bbStayProb))}%` }}
                  />
                </div>
                <div className="mt-1.5 text-[11px] text-slate-500">
                  S&R zone: [{snapshot.supportZone[0]}–{snapshot.supportZone[1]}] & [{snapshot.resistanceZone[0]}–{snapshot.resistanceZone[1]}]
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 pt-3 border-t border-[#1F2A3C]/70 text-xs">
                <div>
                  <div className="text-slate-500">Max Profit / Lot</div>
                  <div className="font-mono tabular-nums text-emerald-400 font-semibold mt-0.5">
                    {formatCurrencyINR(snapshot.maxProfitPerLot)}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Max Loss / Lot</div>
                  <div className="font-mono tabular-nums text-red-400 font-semibold mt-0.5">
                    {formatCurrencyINR(snapshot.maxLossPerLot)}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Est. Margin</div>
                  <div className="font-mono tabular-nums text-slate-100 mt-0.5">
                    {formatCurrencyINR(snapshot.marginRequired)}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Expected ROI</div>
                  <div className="font-mono tabular-nums text-blue-300 mt-0.5">
                    {snapshot.expectedRoiPct}%
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Suggested 4-Leg Iron Condor Structure + Payoff Area Chart */}
          <section className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-5 bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5 flex flex-col justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                  <Layers className="w-4 h-4 text-blue-400" aria-hidden="true" />
                  Suggested Strikes Beyond S&R Zones
                </h2>
                <p className="text-xs text-slate-400 mt-0.5 mb-3">
                  Net Credit ₹{snapshot.netCredit} · Breakevens {snapshot.lowerBreakeven} – {snapshot.upperBreakeven}
                </p>

                <div className="overflow-x-auto border border-[#1F2A3C] rounded-md">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#090C12] text-slate-400 border-b border-[#1F2A3C]">
                      <tr>
                        <th className="py-2 px-3 font-medium">Leg</th>
                        <th className="py-2 px-3 font-medium">Strike</th>
                        <th className="py-2 px-3 font-medium text-right">Premium</th>
                        <th className="py-2 px-3 font-medium text-right">Delta</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2A3C]/70">
                      {snapshot.legs.map((leg) => (
                        <tr key={`${leg.action}-${leg.type}-${leg.strike}`} className="hover:bg-[#141B27]">
                          <td className="py-2.5 px-3">
                            <span className={leg.action === 'BUY' ? 'text-emerald-400 font-medium' : 'text-red-400 font-medium'}>
                              {leg.action}
                            </span>
                            <div className="text-[11px] text-slate-500">{leg.role}</div>
                          </td>
                          <td className="py-2.5 px-3 font-mono tabular-nums text-slate-100">
                            {leg.strike} {leg.type}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-200">
                            ₹{leg.premium.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-400">
                            {leg.delta.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {deployMessage && (
                <div
                  className={`p-2.5 rounded-md text-xs border ${
                    deployMessage.type === 'ok'
                      ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
                      : 'bg-red-950/40 border-red-500/40 text-red-300'
                  }`}
                >
                  {deployMessage.text}
                </div>
              )}

              <button
                type="button"
                onClick={() => setDeployModalOpen(true)}
                className="w-full py-2.5 px-4 bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium rounded-md transition-colors"
              >
                Deploy 4-Leg Iron Condor Basket
              </button>
            </div>

            <div className="xl:col-span-7 bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-100">
                Expiry Payoff Profile & Bollinger Band Boundaries
              </h2>
              <p className="text-xs text-slate-400 mt-0.5 mb-3">
                P&L per lot ({snapshot.lotSize} qty) at {snapshot.expiryDate} expiry
              </p>

              <div className="h-[270px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={payoffData} margin={{ top: 10, right: 16, left: 4, bottom: 0 }}>
                    <defs>
                      <linearGradient id="icPnlFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#10B981" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="#10B981" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" />
                    <XAxis dataKey="price" stroke="#64748B" fontSize={11} tickLine={false} />
                    <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
                    <Tooltip
                      formatter={(v: unknown) => formatCurrencyINR(Number(v))}
                      labelFormatter={(l) => `Price: ₹${l}`}
                      contentStyle={{
                        backgroundColor: '#0B0F17',
                        borderColor: '#1F2A3C',
                        borderRadius: '6px',
                        fontSize: '12px',
                        color: '#F1F5F9',
                      }}
                    />
                    <ReferenceLine y={0} stroke="#64748B" strokeDasharray="3 3" />
                    <ReferenceLine x={snapshot.spotPrice} stroke="#3B82F6" label={{ value: 'Spot', fill: '#60A5FA', fontSize: 10, position: 'top' }} />
                    <ReferenceLine x={snapshot.bbLower} stroke="#F59E0B" strokeDasharray="4 4" label={{ value: 'BB Low', fill: '#FBBF24', fontSize: 10, position: 'insideTopLeft' }} />
                    <ReferenceLine x={snapshot.bbUpper} stroke="#F59E0B" strokeDasharray="4 4" label={{ value: 'BB High', fill: '#FBBF24', fontSize: 10, position: 'insideTopRight' }} />
                    <Area type="monotone" dataKey="pnl" name="Expiry P&L" stroke="#10B981" strokeWidth={2} fill="url(#icPnlFill)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Indicator Charts Grid */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-100">Volatility Compression (IV vs HV10 vs HV30)</h2>
              <p className="text-xs text-slate-400 mt-0.5 mb-3">Rules 2, 3 & 4</p>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={snapshot.volatilitySeries} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" />
                    <XAxis dataKey="day" stroke="#64748B" fontSize={11} tickLine={false} />
                    <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0F17', borderColor: '#1F2A3C', fontSize: '12px' }} />
                    <Line type="monotone" dataKey="iv" name="IV %" stroke="#3B82F6" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="hv10" name="HV(10) %" stroke="#10B981" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="hv30" name="HV(30) %" stroke="#F59E0B" strokeWidth={2} strokeDasharray="4 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-100">ATR(5) vs ATR(20) Range Compression</h2>
              <p className="text-xs text-slate-400 mt-0.5 mb-3">Rule 5</p>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={snapshot.atrSeries} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" />
                    <XAxis dataKey="day" stroke="#64748B" fontSize={11} tickLine={false} />
                    <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0F17', borderColor: '#1F2A3C', fontSize: '12px' }} />
                    <Line type="monotone" dataKey="atr5" name="ATR(5)" stroke="#10B981" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="atr20" name="ATR(20)" stroke="#94A3B8" strokeWidth={2} strokeDasharray="4 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-100">Cash Market Volume Trend (₹ Cr)</h2>
              <p className="text-xs text-slate-400 mt-0.5 mb-3">Rule 6 · 20D avg ₹{snapshot.volume20dAvgCr} Cr</p>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={snapshot.volumeSeries} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" vertical={false} />
                    <XAxis dataKey="day" stroke="#64748B" fontSize={11} tickLine={false} />
                    <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0F17', borderColor: '#1F2A3C', fontSize: '12px' }} />
                    <ReferenceLine y={snapshot.volume20dAvgCr} stroke="#F59E0B" strokeDasharray="4 4" />
                    <Bar dataKey="volumeCr" name="Volume (₹ Cr)" fill="#3B82F6" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-100">ATM Straddle (CE + PE) Intraday Decay</h2>
              <p className="text-xs text-slate-400 mt-0.5 mb-3">
                Rules 8 & 9 · ₹{snapshot.straddleOpen} → ₹{snapshot.straddleCurrent}
              </p>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={snapshot.straddleSeries} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" />
                    <XAxis dataKey="time" stroke="#64748B" fontSize={11} tickLine={false} />
                    <YAxis stroke="#64748B" fontSize={11} tickLine={false} domain={['auto', 'auto']} />
                    <Tooltip contentStyle={{ backgroundColor: '#0B0F17', borderColor: '#1F2A3C', fontSize: '12px' }} />
                    <Line type="monotone" dataKey="straddlePrice" name="Straddle ₹" stroke="#10B981" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="atmIv" name="ATM IV %" stroke="#F59E0B" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Option Chain OI Writing Bar Chart */}
          <section className="bg-[#10151F] border border-[#1F2A3C] rounded-lg p-5">
            <h2 className="text-sm font-semibold text-slate-100">
              Option Chain Short Buildup (Call Writing vs Put Writing, &apos;000 contracts)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 mb-3">
              Rules 7 & 11 · Call OI +{snapshot.callWritingOiChangePct}% · Put OI +{snapshot.putWritingOiChangePct}% · PCR {snapshot.pcr.toFixed(2)}
            </p>
            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={snapshot.optionChain} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1F2A3C" vertical={false} />
                  <XAxis dataKey="strike" stroke="#94A3B8" fontSize={11} tickLine={false} />
                  <YAxis stroke="#64748B" fontSize={11} tickLine={false} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B0F17', borderColor: '#1F2A3C', fontSize: '12px' }} />
                  <Bar dataKey="putOi" name="Put OI ('000)" fill="#10B981" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="callOi" name="Call OI ('000)" fill="#EF4444" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* 14-Condition Table */}
          <section className="bg-[#10151F] border border-[#1F2A3C] rounded-lg overflow-hidden">
            <div className="px-5 py-4 border-b border-[#1F2A3C] flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-slate-100">
                All 14 Iron Condor Evaluation Conditions
              </h2>
              <div className="flex flex-wrap items-center gap-1 bg-[#090C12] border border-[#1F2A3C] rounded-md p-0.5">
                {CATEGORY_TABS.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setCategoryFilter(cat)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded whitespace-nowrap transition-colors ${
                      categoryFilter === cat
                        ? 'bg-[#1A2233] text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#090C12] text-slate-400 border-b border-[#1F2A3C]">
                  <tr>
                    <th className="py-2.5 px-4 font-medium w-10">#</th>
                    <th className="py-2.5 px-3 font-medium">Condition</th>
                    <th className="py-2.5 px-3 font-medium">Current Metric</th>
                    <th className="py-2.5 px-3 font-medium">Target Rule</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-4 font-medium">Explanation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2A3C]/70">
                  {filteredConditions.map((cond) => (
                    <tr key={cond.id} className="hover:bg-[#141B27] align-top">
                      <td className="py-3 px-4 font-mono tabular-nums text-slate-500">
                        {String(cond.id).padStart(2, '0')}
                      </td>
                      <td className="py-3 px-3">
                        <div className="font-medium text-slate-100">{cond.title}</div>
                        <div className="text-[11px] text-slate-500 mt-0.5">{cond.category}</div>
                      </td>
                      <td className="py-3 px-3 font-mono tabular-nums text-slate-200 whitespace-nowrap">
                        {cond.currentValue}
                      </td>
                      <td className="py-3 px-3 text-slate-400 whitespace-nowrap">{cond.targetRule}</td>
                      <td className="py-3 px-3">{renderStatus(cond.status)}</td>
                      <td className="py-3 px-4 text-slate-400 leading-relaxed min-w-[260px]">
                        {cond.rationale}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {/* Basket Confirmation Modal */}
      {deployModalOpen && snapshot && (
        <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4" role="dialog" aria-modal="true">
          <div className="w-full max-w-lg bg-[#10151F] border border-[#1F2A3C] rounded-lg p-6 space-y-4">
            <h3 className="text-base font-semibold text-slate-100">Confirm 4-Leg Iron Condor Basket</h3>
            <p className="text-xs text-slate-400">
              Dispatches 4 live limit orders to FastAPI ({fastApiUrl}) with BUY hedges placed first.
            </p>
            <div className="border border-[#1F2A3C] rounded-md divide-y divide-[#1F2A3C]/70 text-xs font-mono">
              {snapshot.legs.map((leg) => (
                <div key={leg.symbol} className="px-3 py-2 flex items-center justify-between gap-2">
                  <span>
                    <span className={leg.action === 'BUY' ? 'text-emerald-400' : 'text-red-400'}>
                      {leg.action}
                    </span>{' '}
                    {snapshot.lotSize} × {leg.strike} {leg.type}
                  </span>
                  <span className="text-slate-300">@ ₹{leg.premium.toFixed(2)}</span>
                </div>
              ))}
            </div>
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeployModalOpen(false)}
                className="px-4 py-2 text-xs font-medium text-slate-300 bg-[#1A2233] rounded-md hover:bg-[#243047]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeployBasket}
                disabled={deploying}
                className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-500 disabled:opacity-50"
              >
                {deploying ? 'Deploying…' : 'Confirm Live Deploy'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
