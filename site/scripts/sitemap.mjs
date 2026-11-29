import { writeFile } from 'node:fs/promises';
export default function sitemap() {
  let site;
  return {
    name: 'localai-bench-sitemap',
    hooks: {
      'astro:config:done': ({ config }) => { site = config.site; },
      'astro:build:done': async ({ pages, dir }) => {
        const urls = pages.filter(({ pathname }) => !pathname.startsWith('404')).map(({ pathname }) => {
          const location = new URL(pathname, site).href.replaceAll('&', '&amp;');
          return '<url><loc>' + location + '</loc></url>';
        });
        await writeFile(new URL('sitemap.xml', dir), '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + urls.join('') + '</urlset>');
      },
    },
  };
}
