import { defineConfig } from 'astro/config';
import preact from '@astrojs/preact';
import tailwindcss from '@tailwindcss/vite';
import sitemap from './scripts/sitemap.mjs';

export default defineConfig({
  site: process.env.SITE_URL || 'https://lilhwang.com',
  integrations: [preact(), sitemap()],
  vite: { plugins: [tailwindcss()] },
  build: { inlineStylesheets: 'auto' },
  devToolbar: { enabled: false },
});
