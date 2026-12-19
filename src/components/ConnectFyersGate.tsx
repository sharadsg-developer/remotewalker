import { KeyRound } from 'lucide-react';

interface ConnectFyersGateProps {
  onConnect: () => void;
  fastApiUrl: string;
  fastApiOnline: boolean;
}

export function ConnectFyersGate({
  onConnect,
  fastApiUrl,
  fastApiOnline,
}: ConnectFyersGateProps) {
  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4 py-16">
      <div className="w-full max-w-md bg-[#10151F] border border-[#1F2A3C] rounded-lg p-8 text-center space-y-5">
        <div className="w-11 h-11 rounded-md bg-[#161D2B] border border-[#1F2A3C] flex items-center justify-center mx-auto text-blue-400">
          <KeyRound className="w-5 h-5" aria-hidden="true" />
        </div>

        <div className="space-y-2">
          <h1 className="text-lg font-semibold text-slate-100">
            Connect with Fyers API
          </h1>
          <p className="text-xs text-slate-400 leading-relaxed">
            No market data, account balances, positions, or strategy metrics are shown until your live Fyers API session is established through FastAPI.
          </p>
        </div>

        <div className="text-[11px] text-slate-500">
          Bridge: <span className="font-mono text-slate-300">{fastApiUrl}</span>
          <span aria-hidden="true" className="mx-2 text-slate-700">·</span>
          <span className={fastApiOnline ? 'text-emerald-400' : 'text-amber-300'}>
            {fastApiOnline ? 'Online' : 'Offline'}
          </span>
        </div>

        <button
          type="button"
          onClick={onConnect}
          className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-500 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
        >
          <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Connect Fyers API</span>
        </button>
      </div>
    </div>
  );
}
