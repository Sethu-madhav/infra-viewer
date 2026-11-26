import type { AtomicModule, ParamSchema, Params, ParamsOf } from './types';

type ModuleDefinition<S extends ParamSchema> = Omit<AtomicModule<ParamsOf<S>>, 'schema'> & { schema: S };

/**
 * Type-safe module definition helper: `params` inside every hook is inferred from `schema`.
 *
 *   export default defineModule({ meta: {...}, schema: { theta: { type: 'float', ... } },
 *     computeMetrics: (ctx, p) => ({ ... p.theta ... }), createGeometry: ... });
 */
export function defineModule<const S extends ParamSchema>(def: ModuleDefinition<S>): AtomicModule {
  return def as unknown as AtomicModule;
}

/** Default parameter values from a schema. */
export function defaultsOf(schema: ParamSchema): Params {
  const out: Params = {};
  for (const [k, d] of Object.entries(schema)) out[k] = d.default;
  return out;
}

/** Fill missing / invalid params with defaults and clamp numbers to schema ranges. */
export function normalizeParams(schema: ParamSchema, params: Params | undefined): Params {
  const out: Params = {};
  for (const [k, d] of Object.entries(schema)) {
    const v = params?.[k];
    if (d.type === 'bool') out[k] = typeof v === 'boolean' ? v : d.default;
    else if (d.type === 'enum') out[k] = typeof v === 'string' && d.options.some((o) => o.value === v) ? v : d.default;
    else {
      let n = typeof v === 'number' && Number.isFinite(v) ? v : d.default;
      n = Math.min(d.max, Math.max(d.min, n));
      if (d.type === 'int') n = Math.round(n);
      out[k] = n;
    }
  }
  return out;
}

/**
 * When hot-swapping module X → Y in a slot, carry over params whose key and type match
 * (e.g. gpuCount when swapping H200 → B300, numKvHeads when GQA → SWA).
 */
export function carryOverParams(toSchema: ParamSchema, fromParams: Params): Params {
  const carried: Params = {};
  for (const [k, d] of Object.entries(toSchema)) {
    const v = fromParams[k];
    if (v === undefined) continue;
    if ((d.type === 'bool' && typeof v === 'boolean') || (d.type === 'enum' && typeof v === 'string') || ((d.type === 'int' || d.type === 'float') && typeof v === 'number')) carried[k] = v;
  }
  return normalizeParams(toSchema, carried);
}
