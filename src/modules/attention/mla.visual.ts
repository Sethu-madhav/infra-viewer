import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMla } from '@/visuals/builders/attention';
import { buildMlaMicro } from '@/visuals/builders/attentionMicro';

/** MLA: vortex funnel compressing into an ultraviolet latent core (∝ kvLoraRank), expanded by up-projection prisms. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMla(params, theme, ctx);
}

/** Micro: W_DKV → c_KV (cached latent) → W_UK / W_UV, plus the decoupled RoPE key path. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMlaMicro(params, theme, ctx);
}
