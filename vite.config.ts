/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath, URL } from 'node:url';

export default defineConfig({
  // Relative base so the build works under a GitHub Pages project path (/infra-viewer/); routing is hash-based.
  base: './',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  build: {
    target: 'es2022',
    // Default 500 kB limit: vendor code is split by package (and three by build file) below.
    chunkSizeWarningLimit: 500,
    rollupOptions: {
      output: {
        manualChunks(id) {
          // Rollup's CJS interop helpers and the scheduler are used by react-dom itself; keeping them in
          // the react chunk avoids react <-> vendor / react <-> r3f import cycles between chunks.
          if (id.startsWith('\0commonjsHelpers')) return 'react';
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('/scheduler/')) return 'react';
          if (id.includes('/three/build/three.core')) return 'three-core';
          if (id.includes('/three/build/')) return 'three-renderer';
          if (id.includes('/three/examples/') || id.includes('/three-stdlib/')) return 'three-addons';
          if (id.includes('/postprocessing/') || id.includes('/@react-three/postprocessing/')) return 'postfx';
          if (id.includes('/@react-three/drei/')) return 'drei';
          if (id.includes('/@react-three/fiber/') || id.includes('/its-fine/') || id.includes('/react-reconciler/') || id.includes('/scheduler/')) return 'r3f';
          // Anchor to the package root: 'zustand/react/shallow' must not land in the react chunk.
          if (/\/node_modules\/(react|react-dom)\//.test(id)) return 'react';
          return 'vendor';
        },
      },
    },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'tests/**/*.test.ts'],
  },
});
