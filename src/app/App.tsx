import { Suspense, lazy, useEffect } from 'react';
import { installUrlSync, useStore } from '@/state/store';
import { Viewports } from '@/scene/Viewports';
import { TopBar } from '@/ui/TopBar';
import { Sidebar } from '@/ui/Sidebar';
import { Timeline } from '@/ui/Timeline';
import { ChapterStatus, DiffBanner, FieldGuide, HeatLegend, Toasts } from '@/ui/Overlays';
import { useKeyboard } from './useKeyboard';

const TelemetryDrawer = lazy(() => import('@/ui/TelemetryDrawer').then((m) => ({ default: m.TelemetryDrawer })));

export function App() {
  const sidebarOpen = useStore((s) => s.sidebarOpen);
  const telemetryOpen = useStore((s) => s.telemetryOpen);
  useKeyboard();
  useEffect(() => installUrlSync(), []);

  return (
    <div className={`lb-app ${sidebarOpen ? 'has-sidebar' : ''} ${telemetryOpen ? 'has-drawer' : ''}`}>
      <Viewports />
      <div className="lb-hud">
        <TopBar />
        <ChapterStatus />
        <DiffBanner />
        {sidebarOpen && <Sidebar />}
        {telemetryOpen && (
          <Suspense fallback={null}>
            <TelemetryDrawer />
          </Suspense>
        )}
        <HeatLegend />
        <FieldGuide />
        <Timeline />
        <Toasts />
      </div>
    </div>
  );
}
