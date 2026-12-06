import { defineConfig } from 'vite';

export default defineConfig({
  // relative asset paths, so the build works from any folder (GitHub Pages serves it under /<repo>/)
  base: './',
  // the sim's data (../sim/good_styles.json) lives beside the viewer
  server: { fs: { allow: ['..'] } },
  worker: { format: 'es' },
});
