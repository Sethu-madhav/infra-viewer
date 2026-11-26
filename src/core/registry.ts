import type { AtomicModule, SlotId } from './types';
import { SLOT_IDS } from './slots';

/**
 * Auto-discovery: every `src/modules/**\/*.module.ts` file default-exports one module
 * or an array of modules. Dropping in a file is all it takes to add a module.
 */
type ModuleFile = { default: AtomicModule | AtomicModule[] };

const files = import.meta.glob<ModuleFile>('../modules/**/*.module.ts', { eager: true });

export class ModuleRegistry {
  private byId = new Map<string, AtomicModule>();
  private bySlot = new Map<SlotId, AtomicModule[]>();

  constructor(modules: Iterable<AtomicModule>) {
    for (const s of SLOT_IDS) this.bySlot.set(s, []);
    for (const m of modules) this.register(m);
  }

  register(m: AtomicModule): void {
    if (this.byId.has(m.meta.id)) throw new Error(`Duplicate module id "${m.meta.id}"`);
    if (!this.bySlot.has(m.meta.slot)) throw new Error(`Module "${m.meta.id}" targets unknown slot "${m.meta.slot}"`);
    this.byId.set(m.meta.id, m);
    const list = this.bySlot.get(m.meta.slot)!;
    list.push(m);
    list.sort((a, b) => (a.meta.order ?? 100) - (b.meta.order ?? 100) || a.meta.name.localeCompare(b.meta.name));
  }

  get(id: string): AtomicModule | undefined {
    return this.byId.get(id);
  }

  require(id: string): AtomicModule {
    const m = this.byId.get(id);
    if (!m) throw new Error(`Unknown module "${id}"`);
    return m;
  }

  forSlot(slot: SlotId): readonly AtomicModule[] {
    return this.bySlot.get(slot) ?? [];
  }

  all(): AtomicModule[] {
    return [...this.byId.values()];
  }
}

function collect(): AtomicModule[] {
  const out: AtomicModule[] = [];
  for (const path of Object.keys(files).sort()) {
    const exp = files[path]!.default;
    if (!exp) throw new Error(`${path} has no default export`);
    out.push(...(Array.isArray(exp) ? exp : [exp]));
  }
  return out;
}

export const registry = new ModuleRegistry(collect());
