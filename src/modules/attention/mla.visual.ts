import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMla } from '@/visuals/builders/attention';
import { buildMlaMicro } from '@/visuals/builders/attentionMicro';

/** MLA: a clay latent tier (∝ kvLoraRank) between W_UK / W_UV platters, optional c_Q collar and decoupled RoPE key tube. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMla(params, theme, ctx);
}

/** Micro: W_DKV → c_KV + k_R (all that is cached) → W_UK / W_UV re-expanded per pass, the query path, the absorption bridge and the RoPE key path. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMlaMicro(params, theme, ctx);
}
