"""Check the rendered public site, its internal links and per-page search metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import urllib.error
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()
        self.anchors = set()
        self.meta = {}
        self.canonical = self.og = None
        self.schemas = []
        self.ld = None
        self.rows = 0
        self.has_cells = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.anchors.add(a["id"])
        if tag == "script" and a.get("type") == "application/ld+json":
            self.ld = []
        if tag in {"a", "link", "img", "script", "astro-island"}:
            self.links.update(a[k] for k in ("href", "src", "component-url", "renderer-url") if a.get(k))
        if tag == "meta":
            self.meta[a.get("name") or a.get("property")] = a.get("content", "")
            if a.get("property") == "og:image":
                self.og = a.get("content")
        if tag == "link" and "canonical" in a.get("rel", "").split():
            self.canonical = a.get("href")
        if tag == "tr":
            self.has_cells = False
        if tag == "td":
            self.has_cells = True

    def handle_data(self, text):
        if self.ld is not None:
            self.ld.append(text)

    def handle_endtag(self, tag):
        if tag == "script" and self.ld is not None:
            self.schemas.append(json.loads("".join(self.ld)))
            self.ld = None
        if tag == "tr" and self.has_cells:
            self.rows += 1
            self.has_cells = False


def schema_nodes(node):
    if isinstance(node, list):
        for item in node:
            yield from schema_nodes(item)
    elif isinstance(node, dict):
        kind = node.get("@type", [])
        for name in kind if isinstance(kind, list) else [kind]:
            yield name, node
        yield from schema_nodes(node.get("@graph"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default="https://lilhwang.com/")
    parser.add_argument("--deployment", help="Fetch from one immutable Pages deployment while checking production canonicals")
    parser.add_argument("--output", type=Path, help="Save the audit summary as JSON")
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parents[1] / "site/dist")
    args = parser.parse_args()
    origin = args.origin.rstrip("/") + "/"
    host = urlsplit(origin).netloc
    deploy_host = urlsplit(args.deployment).netloc if args.deployment else host
    def fetch(url):
        address = urlsplit(url)
        url = urlunsplit((address.scheme, deploy_host, address.path, address.query, ""))
        req = Request(url, headers={"User-Agent": "LocalAIBench-ReleaseCheck/1"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=30) as res:
                    return res.read()
            except (OSError, urllib.error.URLError):
                if attempt == 2:
                    raise
    sitemap = {x.text for x in ET.fromstring(fetch(urljoin(origin, "sitemap.xml"))).findall(".//{*}loc")}
    def parse(path):
        relative = path.parent.relative_to(args.dist).as_posix()
        url = origin if relative == "." else urljoin(origin, relative + "/")
        page = Page()
        page.feed(fetch(url).decode("utf-8"))
        return url, page
    files = list(args.dist.rglob("index.html"))
    attempts = json.loads(fetch(urljoin(origin, "data/attempts.json")))
    model_names = {m["name"]: m["slug"] for m in json.loads((Path(__file__).resolve().parents[1] / "data/models.json").read_text())}
    measured_models = {r["model"].get("id") or r["model"].get("slug") or model_names.get(r["model"]["name"])
                       for r in attempts if r["status"] in ("ok", "oom") or r["status"] == "error" and r["model"].get("sha256")}
    licensed_datasets = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        pages = dict(pool.map(parse, files))
        issues, targets, images = [], set(), {}
        for url, page in pages.items():
            canonical = (page.canonical or "").rstrip("/")
            if canonical != url.rstrip("/"):
                issues.append(f"Canonical mismatch {url}: {page.canonical}")
            excluded = "noindex" in page.meta.get("robots", "").lower()
            if excluded and url in sitemap:
                issues.append(f"Noindex page in sitemap: {url}")
            path = urlsplit(url).path.strip("/").split("/")
            if len(path) == 2 and path[0] == "models":
                measured = path[1] in measured_models
                if (url in sitemap) != measured or excluded == measured:
                    issues.append(f"Model indexability differs from measured coverage: {url}")
            nodes = list(schema_nodes(page.schemas))
            if "/can-i-run/" in url:
                if not {"FAQPage", "Dataset"} <= {kind for kind, _ in nodes}:
                    issues.append(f"Missing pair structured data: {url}")
            for kind, node in nodes:
                if kind != "Dataset":
                    continue
                license_url = node.get("license", "")
                if not isinstance(license_url, str) or not license_url.startswith(origin):
                    issues.append(f"Missing public dataset terms: {url}")
                    continue
                document, anchor = urldefrag(license_url)
                if document not in pages or not anchor or anchor not in pages[document].anchors:
                    issues.append(f"Missing dataset license section: {license_url}")
                else:
                    licensed_datasets += 1
            if page.og:
                images[url] = urljoin(url, page.og)
            else:
                issues.append(f"Missing OG image: {url}")
            for href in page.links:
                target = urldefrag(urljoin(url, href))[0]
                target_path = urlsplit(target)
                if target_path.netloc == host:
                    # Every calculator query is handled by the same static document.
                    file_url = urlunsplit((target_path.scheme, host, target_path.path, "", ""))
                    if file_url not in pages:
                        targets.add(file_url)
        def check_resource(target):
            try:
                fetch(target)
            except OSError as exc:
                return f"{target}: {exc}"
        issues.extend(error for error in pool.map(check_resource, targets) if error)
        digests = dict(zip(images, pool.map(lambda u: sha256(fetch(u)).hexdigest(), images.values())))
        pair_digests = [digest for url, digest in digests.items() if "/can-i-run/" in url]
        if len(set(digests.values())) != len(images):
            issues.append("Some pages use identical OG images")
    data_rows = pages[urljoin(origin, "data/")].rows
    if data_rows < len(attempts):
        issues.append(f"Only {data_rows} HTML data rows for {len(attempts)} published attempts")
    if fetch(urljoin(origin, "ads.txt")):
        issues.append("ads.txt contains data")
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), origin=origin,
                  deployment=args.deployment or origin, html_pages=len(pages), sitemap_urls=len(sitemap),
                  extra_internal_resources=len(targets), distinct_page_images=len(set(digests.values())),
                  pair_pages=len(pair_digests), distinct_pair_images=len(set(pair_digests)),
                  licensed_datasets=licensed_datasets,
                  attempts=len(attempts), server_rendered_data_rows=data_rows, issues=issues)
    formatted = json.dumps(report, indent=2)
    print(formatted)
    if args.output:
        args.output.write_text(formatted + "\n")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
