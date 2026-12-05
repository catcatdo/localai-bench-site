import { readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = new URL('../', import.meta.url);
const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim();

function sourceDate(pathname) {
  const name = pathname || 'index';
  const sources = [`src/pages/${name}.astro`, `src/pages/${name}/index.astro`, `public/${name}/index.html`];
  const source = sources.find(path => existsSync(fileURLToPath(new URL(path, root))));
  if (!source) throw new Error(`Missing lastmod source for /${pathname}`);
  // A shallow boundary can appear to have changed every file in the checkout.
  if (git('rev-parse', '--is-shallow-repository') === 'true') {
    const remote = git('remote').split('\n').includes('origin')
      ? 'origin' : 'https://github.com/catcatdo/localai-bench-site.git';
    git('fetch', '--unshallow', '--no-tags', remote, git('rev-parse', 'HEAD'));
  }
  const committed = git('log', '-1', '--format=%cI', '--', source);
  if (!committed) throw new Error(`Missing Git history for ${source}`);
  return new Date(committed).toISOString();
}

export default function sitemap() {
  let site;
  return {
    name: 'localai-bench-sitemap',
    hooks: {
      'astro:config:done': ({ config }) => { site = config.site; },
      'astro:build:done': async ({ pages, dir }) => {
        const urls = [];
        for (const { pathname } of [...pages, { pathname: 'pocket/' }]) {
          const relative = pathname.replace(/^\/+|\/+$/g, '');
          if (relative === '404' || relative === '404.html') continue;
          const file = new URL(relative ? relative + '/index.html' : 'index.html', dir);
          const html = await readFile(file, 'utf8');
          if (/<meta name="robots" content="noindex,follow"/i.test(html)) continue;
          const location = new URL(relative ? relative + '/' : '/', site).href.replaceAll('&','&amp;');
          const measured = html.match(/<meta name="dcterms\.modified" content="([^"]+)"/);
          const lastmod = measured?.[1] ?? sourceDate(relative);
          urls.push(`<url><loc>${location}</loc><lastmod>${lastmod}</lastmod></url>`);
        }
        await writeFile(new URL('sitemap.xml', dir), '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + urls.join('') + '</urlset>');
      },
    },
  };
}
