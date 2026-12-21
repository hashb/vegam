const RELEASE_TAG_RE = /^v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;
const VERSION_EXACT_RE = /^\/(stable|latest|v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$/;
const VERSION_PATH_RE = /^\/(stable|latest|v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\/(.*)$/;

const ROBOTS_TXT = [
  "User-agent: *",
  "Allow: /stable/",
  "Disallow: /latest/",
  "Sitemap: https://docs.vegam.fyi/stable/sitemap.xml",
  "",
].join("\n");

const CONTENT_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".xml": "application/xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
  ".wasm": "application/wasm",
  ".inv": "application/octet-stream",
  ".map": "application/json; charset=utf-8",
};

const IMMUTABLE_SUBPREFIXES = ["_static/", "_images/", "_downloads/"];

interface VersionManifest {
  stable?: string | null;
}

function redirect(location: string, status: 301 | 302, maxAge = 300): Response {
  return new Response(null, {
    status,
    headers: {
      Location: location,
      "Cache-Control": `public, max-age=${maxAge}`,
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function fallbackNotFoundHtml(): string {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Page not found — vegam</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 4rem auto; max-width: 36rem; padding: 0 1.5rem; line-height: 1.6; color: #191919; }
    a { color: #1f5fbf; }
    @media (prefers-color-scheme: dark) { body { background: #131416; color: #efefef; } a { color: #7fb0ff; } }
  </style>
</head>
<body>
  <h1>404 — Page not found</h1>
  <p>This documentation page does not exist for the requested version.</p>
  <p><a href="/stable/">Go to stable docs</a> · <a href="/latest/">Go to latest (main) docs</a></p>
</body>
</html>
`;
}

function decodeRelativePath(raw: string): string | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    return null;
  }
  if (decoded.startsWith("/") || decoded.includes("\0") || decoded.includes("\\")) {
    return null;
  }
  if (decoded.split("/").some((segment) => segment === "..")) {
    return null;
  }
  return decoded;
}

function contentTypeFor(key: string): string | undefined {
  const slash = key.lastIndexOf("/");
  const dot = key.lastIndexOf(".");
  if (dot <= slash) return undefined;
  return CONTENT_TYPES[key.slice(dot).toLowerCase()];
}

function hasFileExtension(relativePath: string): boolean {
  const lastSegment = relativePath.split("/").pop() ?? "";
  return lastSegment.includes(".");
}

function cacheControlFor(prefix: string, relativePath: string): string {
  if (prefix.startsWith("v")) {
    if (IMMUTABLE_SUBPREFIXES.some((sub) => relativePath.startsWith(sub))) {
      return "public, max-age=31536000, immutable";
    }
    return "public, max-age=3600, stale-while-revalidate=86400";
  }
  return "public, max-age=300, stale-while-revalidate=3600";
}

async function readStableVersion(bucket: R2Bucket): Promise<string | null> {
  const obj = await bucket.get("versions.json");
  if (!obj) return null;
  try {
    const manifest = (await obj.json()) as VersionManifest;
    if (typeof manifest.stable === "string" && RELEASE_TAG_RE.test(manifest.stable)) {
      return manifest.stable;
    }
  } catch (error) {
    console.error(
      JSON.stringify({
        message: "failed to parse versions.json",
        error: error instanceof Error ? error.message : String(error),
      }),
    );
  }
  return null;
}

async function notFoundResponse(
  bucket: R2Bucket,
  method: string,
  storagePrefix?: string,
): Promise<Response> {
  const headers = new Headers({
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Robots-Tag": "noindex, nofollow",
  });
  if (storagePrefix) {
    const page = await bucket.get(`${storagePrefix}/404.html`);
    if (page) {
      return new Response(method === "HEAD" ? null : page.body, { status: 404, headers });
    }
  }
  return new Response(method === "HEAD" ? null : fallbackNotFoundHtml(), { status: 404, headers });
}

function isBodyObject(obj: R2Object | R2ObjectBody): obj is R2ObjectBody {
  return "body" in obj;
}

async function serveVersionedPath(
  request: Request,
  env: Env,
  prefix: string,
  rawRest: string,
  search: string,
): Promise<Response> {
  const decodedRest = decodeRelativePath(rawRest);
  if (decodedRest === null) {
    return new Response("Bad Request", {
      status: 400,
      headers: { "Content-Type": "text/plain; charset=utf-8", "X-Content-Type-Options": "nosniff" },
    });
  }

  let storagePrefix = prefix;
  if (prefix === "stable") {
    const stable = await readStableVersion(env.DOCS_BUCKET);
    if (!stable) {
      return redirect(`/latest/${rawRest}${search}`, 302);
    }
    storagePrefix = stable;
  }

  const key =
    decodedRest === "" || decodedRest.endsWith("/")
      ? `${storagePrefix}/${decodedRest}index.html`
      : `${storagePrefix}/${decodedRest}`;

  const obj = await env.DOCS_BUCKET.get(key, { onlyIf: request.headers });
  if (obj === null) {
    if (decodedRest !== "" && !decodedRest.endsWith("/") && !hasFileExtension(decodedRest)) {
      const dirIndex = await env.DOCS_BUCKET.head(`${storagePrefix}/${decodedRest}/index.html`);
      if (dirIndex !== null) {
        return redirect(`/${prefix}/${rawRest}/${search}`, 301);
      }
    }
    return notFoundResponse(env.DOCS_BUCKET, request.method, storagePrefix);
  }

  const headers = new Headers();
  obj.writeHttpMetadata(headers);
  if (!headers.has("Content-Type")) {
    const guessed = contentTypeFor(key);
    if (guessed) headers.set("Content-Type", guessed);
  }
  headers.set("ETag", obj.httpEtag);
  headers.set("Cache-Control", cacheControlFor(prefix, decodedRest));
  headers.set("X-Content-Type-Options", "nosniff");

  if (prefix === "latest") {
    headers.set("X-Robots-Tag", "noindex, nofollow");
  } else if (prefix.startsWith("v")) {
    headers.set("X-Robots-Tag", "noindex, follow");
  }

  if (!isBodyObject(obj)) {
    return new Response(null, { status: 304, headers });
  }

  return new Response(request.method === "HEAD" ? null : obj.body, { status: 200, headers });
}

async function handleLegacyPath(request: Request, env: Env, url: URL): Promise<Response> {
  const rawTrimmed = url.pathname.slice(1);
  const decodedTrimmed = decodeRelativePath(rawTrimmed);
  if (decodedTrimmed === null) {
    return new Response("Bad Request", {
      status: 400,
      headers: { "Content-Type": "text/plain; charset=utf-8", "X-Content-Type-Options": "nosniff" },
    });
  }

  const stable = await readStableVersion(env.DOCS_BUCKET);
  const targetPrefix = stable ?? "latest";
  const redirectBase = stable ? "stable" : "latest";

  const candidateKey =
    decodedTrimmed === "" || decodedTrimmed.endsWith("/")
      ? `${targetPrefix}/${decodedTrimmed}index.html`
      : `${targetPrefix}/${decodedTrimmed}`;
  if ((await env.DOCS_BUCKET.head(candidateKey)) !== null) {
    return redirect(`/${redirectBase}/${rawTrimmed}${url.search}`, 302);
  }

  if (decodedTrimmed !== "" && !decodedTrimmed.endsWith("/") && !hasFileExtension(decodedTrimmed)) {
    if ((await env.DOCS_BUCKET.head(`${targetPrefix}/${decodedTrimmed}/index.html`)) !== null) {
      return redirect(`/${redirectBase}/${rawTrimmed}/${url.search}`, 302);
    }
  }

  return notFoundResponse(env.DOCS_BUCKET, request.method, targetPrefix);
}

async function handleRequest(request: Request, env: Env): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: {
        Allow: "GET, HEAD",
        "Content-Type": "text/plain; charset=utf-8",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  const url = new URL(request.url);
  const { pathname, search } = url;

  if (pathname === "/") {
    return redirect("/stable/", 302);
  }

  if (pathname === "/robots.txt") {
    return new Response(request.method === "HEAD" ? null : ROBOTS_TXT, {
      status: 200,
      headers: {
        "Content-Type": "text/plain; charset=utf-8",
        "Cache-Control": "public, max-age=3600",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  if (pathname === "/versions.json") {
    const obj = await env.DOCS_BUCKET.get("versions.json", { onlyIf: request.headers });
    if (obj === null) {
      return new Response(
        request.method === "HEAD" ? null : JSON.stringify({ error: "versions.json not found" }),
        {
          status: 404,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
          },
        },
      );
    }
    const headers = new Headers();
    obj.writeHttpMetadata(headers);
    headers.set("Content-Type", "application/json; charset=utf-8");
    headers.set("ETag", obj.httpEtag);
    headers.set("Cache-Control", "public, max-age=60, stale-while-revalidate=300");
    headers.set("X-Content-Type-Options", "nosniff");
    if (!isBodyObject(obj)) {
      return new Response(null, { status: 304, headers });
    }
    return new Response(request.method === "HEAD" ? null : obj.body, { status: 200, headers });
  }

  if (pathname === "/favicon.ico" || pathname === "/favicon.svg") {
    return redirect("/stable/_static/favicon.svg", 302);
  }

  const exactMatch = VERSION_EXACT_RE.exec(pathname);
  if (exactMatch) {
    const prefix = exactMatch[1];
    return redirect(`${pathname}/${search}`, prefix.startsWith("v") ? 301 : 302);
  }

  const versionMatch = VERSION_PATH_RE.exec(pathname);
  if (versionMatch) {
    return serveVersionedPath(request, env, versionMatch[1], versionMatch[2], search);
  }

  return handleLegacyPath(request, env, url);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    try {
      return await handleRequest(request, env);
    } catch (error) {
      console.error(
        JSON.stringify({
          message: "unhandled error",
          method: request.method,
          path: new URL(request.url).pathname,
          error: error instanceof Error ? error.message : String(error),
        }),
      );
      return new Response("Internal Server Error", {
        status: 500,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }
  },
} satisfies ExportedHandler<Env>;
