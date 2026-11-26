import { useLayoutEffect, useMemo, useRef, type CSSProperties, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { useFrame, useThree } from '@react-three/fiber';
import { Vector3, type Group } from 'three';

interface Props {
  position: readonly [number, number, number] | Vector3;
  /** Centre the content on the anchor (translate −50%, −50%). */
  center?: boolean;
  zIndex?: number;
  pointerEvents?: CSSProperties['pointerEvents'];
  style?: CSSProperties;
  className?: string;
  children?: ReactNode;
  /** Called every frame while visible with the wrapper element and the anchor's canvas-pixel coords. */
  onFrame?: (el: HTMLDivElement, x: number, y: number) => void;
}

/**
 * Minimal replacement for drei's <Html>. drei unmounts its private React root synchronously
 * inside the parent's commit, which under React 19 logs "Attempted to synchronously unmount a
 * root while React was already rendering" and can crash with a `removeChild` NotFoundError when
 * several labels unmount at once (zoom change, A/B split). This version detaches the element
 * immediately but defers `root.unmount()` to a macrotask, and uses a fresh container per mount.
 * Screen-space projection happens in useFrame and only touches `style.transform`.
 */
export function SceneHtml({ position, center = false, zIndex = 20, pointerEvents = 'auto', style, className, children, onFrame }: Props) {
  const gl = useThree((s) => s.gl);
  const anchor = useRef<Group>(null);
  const elRef = useRef<HTMLDivElement | null>(null);
  const rootRef = useRef<Root | null>(null);
  const lastTransform = useRef('');
  const v = useMemo(() => new Vector3(), []);

  useLayoutEffect(() => {
    const target = gl.domElement.parentElement;
    if (!target) return;
    const el = document.createElement('div');
    el.style.cssText = `position:absolute;top:0;left:0;z-index:${zIndex};pointer-events:none;will-change:transform;transform:translate3d(-9999px,-9999px,0)`;
    target.appendChild(el);
    const root = createRoot(el);
    elRef.current = el;
    rootRef.current = root;
    lastTransform.current = '';
    return () => {
      elRef.current = null;
      rootRef.current = null;
      el.remove();
      setTimeout(() => root.unmount(), 0);
    };
  }, [gl, zIndex]);

  useLayoutEffect(() => {
    rootRef.current?.render(
      <div className={className} style={{ position: 'absolute', transform: center ? 'translate3d(-50%,-50%,0)' : undefined, pointerEvents, ...style }}>
        {children}
      </div>,
    );
  });

  useFrame(({ camera, size }) => {
    const el = elRef.current;
    const g = anchor.current;
    if (!el || !g) return;
    v.setFromMatrixPosition(g.matrixWorld).project(camera);
    const visible = v.z > -1 && v.z < 1 && Math.abs(v.x) < 1.6 && Math.abs(v.y) < 1.6;
    const x = (v.x * 0.5 + 0.5) * size.width;
    const y = (-v.y * 0.5 + 0.5) * size.height;
    const t = visible ? `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,0)` : 'translate3d(-9999px,-9999px,0)';
    if (visible) onFrame?.(el, x, y);
    if (t !== lastTransform.current) {
      el.style.transform = t;
      lastTransform.current = t;
    }
  });

  const pos = position instanceof Vector3 ? position : new Vector3(position[0], position[1], position[2]);
  return <group ref={anchor} position={pos} />;
}
