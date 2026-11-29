import { readFile, writeFile } from 'node:fs/promises';

export default function sitemap() {
  let site;
  return {
    name: 'localai-bench-sitemap',
    hooks: {
      'astro:config:done': ({ config }) => { site = config.site; },
      'astro:build:done': async ({ pages, dir }) => {
        const urls = [];
        for (const { pathname } of pages) {
          const relative = pathname.replace(/^\/+|\/+$/g, '');
          if (relative === '404' || relative === '404.html') continue;
          const file = new URL(relative ? relative + '/index.html' : 'index.html', dir);
          const html = await readFile(file, 'utf8');
          if (/<meta name="robots" content="noindex,follow"/i.test(html)) continue;
          const location = new URL(relative ? relative + '/' : '/', site).href.replaceAll('&','&amp;');
          urls.push('<url><loc>' + location + '</loc></url>');
        }
        await writeFile(new URL('sitemap.xml', dir), '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + urls.join('') + '</urlset>');
      },
    },
  };
}
