import { Suspense, lazy, useEffect } from 'react';
import { installUrlSync, useStore } from '@/state/store';
import { Viewports } from '@/scene/Viewports';
import { TopBar } from '@/ui/TopBar';
import { Sidebar } from '@/ui/Sidebar';
import { Timeline } from '@/ui/Timeline';
import { ChapterStatus, FieldGuide, HeatLegend, Toasts } from '@/ui/Overlays';
import { LibraryDetails, LibraryIndex, LibraryStatus } from '@/ui/Library';
import { useLibrary } from '@/state/library';
import { useKeyboard } from './useKeyboard';

const TelemetryDrawer = lazy(() => import('@/ui/TelemetryDrawer').then((m) => ({ default: m.TelemetryDrawer })));

export function App() {
  const sidebarOpen = useStore((s) => s.sidebarOpen);
  const telemetryOpen = useStore((s) => s.telemetryOpen);
  const library = useLibrary((s) => s.open);
  const libIndex = useLibrary((s) => s.indexOpen);
  const libInfo = useLibrary((s) => s.infoOpen);
  useKeyboard();
  useEffect(() => installUrlSync(), []);
  const left = library ? libIndex : sidebarOpen;
  const right = library ? libInfo : telemetryOpen;

  return (
    <div className={`lb-app ${left ? 'has-sidebar' : ''} ${right ? 'has-drawer' : ''} ${library ? 'is-library' : ''}`}>
      <Viewports />
      <div className="lb-hud">
        <TopBar />
        {library ? (
          <>
            <LibraryStatus />
            {libIndex && <LibraryIndex />}
            {libInfo && <LibraryDetails />}
          </>
        ) : (
          <>
            <ChapterStatus />
            {sidebarOpen && <Sidebar />}
            {telemetryOpen && (
              <Suspense fallback={null}>
                <TelemetryDrawer />
              </Suspense>
            )}
            <HeatLegend />
          </>
        )}
        <FieldGuide />
        <Timeline />
        <Toasts />
      </div>
    </div>
  );
}
