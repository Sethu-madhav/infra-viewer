/** Anything with a dispose() — geometries, materials, textures, render targets, InstancedMesh. */
export interface Disposable {
  dispose(): void;
}

/**
 * Disposer bag: track every GPU resource a visual creates, free them all at once.
 * `add` returns its argument so it can wrap constructors inline:
 *   const geo = bag.add(new BoxGeometry());
 */
export class Bag {
  private items: Disposable[] = [];
  private disposed = false;

  add<T extends Disposable>(item: T): T {
    if (this.disposed) {
      item.dispose();
      return item;
    }
    this.items.push(item);
    return item;
  }

  get size(): number {
    return this.items.length;
  }

  dispose(): void {
    for (let i = this.items.length - 1; i >= 0; i--) {
      try {
        this.items[i].dispose();
      } catch {
        /* ignore double-dispose */
      }
    }
    this.items.length = 0;
    this.disposed = true;
  }
}
