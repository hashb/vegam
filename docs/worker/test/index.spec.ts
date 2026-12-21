import { reset } from "cloudflare:test";
import { env, exports } from "cloudflare:workers";
import { afterEach, describe, expect, it } from "vitest";

const ORIGIN = "https://docs.vegam.fyi";

async function seedDocs(stable: string | null = "v0.0.4"): Promise<void> {
  const manifest = {
    stable,
    versions: [
      ...(stable
        ? [{ name: "stable", version: stable, label: `stable (${stable})`, url: "/stable/", kind: "alias" }]
        : []),
      { name: "latest", version: "main", label: "latest (main)", url: "/latest/", kind: "dev" },
      ...(stable ? [{ name: stable, version: stable, label: stable, url: `/${stable}/`, kind: "release" }] : []),
    ],
  };

  await env.DOCS_BUCKET.put("versions.json", JSON.stringify(manifest), {
    httpMetadata: { contentType: "application/json; charset=utf-8" },
  });
  await env.DOCS_BUCKET.put("latest/index.html", "<h1>latest</h1>", {
    httpMetadata: { contentType: "text/html; charset=utf-8" },
  });
  await env.DOCS_BUCKET.put("v0.0.4/index.html", "<h1>v0.0.4</h1>", {
    httpMetadata: { contentType: "text/html; charset=utf-8" },
  });
  await env.DOCS_BUCKET.put("v0.0.4/rust.html", "<h1>rust</h1>", {
    httpMetadata: { contentType: "text/html; charset=utf-8" },
  });
  await env.DOCS_BUCKET.put("v0.0.4/guide/index.html", "<h1>guide</h1>", {
    httpMetadata: { contentType: "text/html; charset=utf-8" },
  });
  await env.DOCS_BUCKET.put("v0.0.4/_static/app.js", "console.log('ok');", {
    httpMetadata: { contentType: "text/javascript; charset=utf-8" },
  });
}

function fetchDocs(path: string, init?: RequestInit): Promise<Response> {
  return exports.default.fetch(new Request(`${ORIGIN}${path}`, init));
}

describe("vegam-docs Worker", () => {
  afterEach(async () => {
    await reset();
  });

  it("redirects root to /stable/", async () => {
    await seedDocs();
    const res = await fetchDocs("/", { redirect: "manual" });
    expect(res.status).toBe(302);
    expect(res.headers.get("Location")).toBe("/stable/");
  });

  it("normalizes missing trailing slashes on version prefixes", async () => {
    await seedDocs();

    const stableRes = await fetchDocs("/stable", { redirect: "manual" });
    expect(stableRes.status).toBe(302);
    expect(stableRes.headers.get("Location")).toBe("/stable/");

    const latestRes = await fetchDocs("/latest", { redirect: "manual" });
    expect(latestRes.status).toBe(302);
    expect(latestRes.headers.get("Location")).toBe("/latest/");

    const tagRes = await fetchDocs("/v0.0.4", { redirect: "manual" });
    expect(tagRes.status).toBe(301);
    expect(tagRes.headers.get("Location")).toBe("/v0.0.4/");
  });

  it("serves /stable/ from the manifest stable version without X-Robots-Tag", async () => {
    await seedDocs();
    const res = await fetchDocs("/stable/");
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
    expect(res.headers.get("X-Robots-Tag")).toBeNull();
    expect(await res.text()).toBe("<h1>v0.0.4</h1>");
  });

  it("redirects /stable/guide to /stable/guide/ when directory index exists", async () => {
    await seedDocs();
    const res = await fetchDocs("/stable/guide", { redirect: "manual" });
    expect(res.status).toBe(301);
    expect(res.headers.get("Location")).toBe("/stable/guide/");
  });

  it("redirects /stable/ to /latest/ when no stable release exists yet", async () => {
    await seedDocs(null);
    const res = await fetchDocs("/stable/", { redirect: "manual" });
    expect(res.status).toBe(302);
    expect(res.headers.get("Location")).toBe("/latest/");
  });

  it("marks /latest/ responses as noindex, nofollow", async () => {
    await seedDocs();
    const res = await fetchDocs("/latest/index.html");
    expect(res.status).toBe(200);
    expect(res.headers.get("X-Robots-Tag")).toBe("noindex, nofollow");
    expect(await res.text()).toBe("<h1>latest</h1>");
  });

  it("serves immutable cache headers and noindex, follow for tagged releases", async () => {
    await seedDocs();
    const res = await fetchDocs("/v0.0.4/_static/app.js");
    expect(res.status).toBe(200);
    expect(res.headers.get("Cache-Control")).toBe("public, max-age=31536000, immutable");
    expect(res.headers.get("X-Robots-Tag")).toBe("noindex, follow");
    expect(await res.text()).toBe("console.log('ok');");
  });

  it("redirects legacy unprefixed paths that exist and returns 404 for unknown paths", async () => {
    await seedDocs();

    const rustRes = await fetchDocs("/rust.html", { redirect: "manual" });
    expect(rustRes.status).toBe(302);
    expect(rustRes.headers.get("Location")).toBe("/stable/rust.html");

    const guideRes = await fetchDocs("/guide", { redirect: "manual" });
    expect(guideRes.status).toBe(302);
    expect(guideRes.headers.get("Location")).toBe("/stable/guide/");

    const probeRes = await fetchDocs("/wp-login.php", { redirect: "manual" });
    expect(probeRes.status).toBe(404);
    expect(probeRes.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
  });

  it("returns 404 HTML for missing versioned pages and serves custom 404.html when present", async () => {
    await seedDocs();

    const missing = await fetchDocs("/v0.0.4/missing.html");
    expect(missing.status).toBe(404);
    expect(missing.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
    expect(await missing.text()).toContain("404");

    await env.DOCS_BUCKET.put("v0.0.4/404.html", "<h1>custom 404</h1>", {
      httpMetadata: { contentType: "text/html; charset=utf-8" },
    });
    const customMissing = await fetchDocs("/v0.0.4/missing.html");
    expect(customMissing.status).toBe(404);
    expect(await customMissing.text()).toBe("<h1>custom 404</h1>");
  });

  it("serves /versions.json and /robots.txt", async () => {
    await seedDocs();

    const versionsRes = await fetchDocs("/versions.json");
    expect(versionsRes.status).toBe(200);
    expect(versionsRes.headers.get("Content-Type")).toBe("application/json; charset=utf-8");
    expect(versionsRes.headers.get("Cache-Control")).toBe("public, max-age=60, stale-while-revalidate=300");
    const data = (await versionsRes.json()) as { stable: string };
    expect(data.stable).toBe("v0.0.4");

    const robotsRes = await fetchDocs("/robots.txt");
    expect(robotsRes.status).toBe(200);
    const robots = await robotsRes.text();
    expect(robots).toContain("Disallow: /latest/");
    expect(robots).toContain("Sitemap: https://docs.vegam.fyi/stable/sitemap.xml");
  });

  it("supports HEAD, rejects non-GET/HEAD with 405, and returns 304 for matching ETag", async () => {
    await seedDocs();

    const headRes = await fetchDocs("/stable/rust.html", { method: "HEAD" });
    expect(headRes.status).toBe(200);
    expect(await headRes.text()).toBe("");
    const etag = headRes.headers.get("ETag");
    expect(etag).toBeTruthy();

    const notModified = await fetchDocs("/stable/rust.html", {
      headers: { "If-None-Match": etag! },
    });
    expect(notModified.status).toBe(304);
    expect(await notModified.text()).toBe("");

    const postRes = await fetchDocs("/stable/", { method: "POST" });
    expect(postRes.status).toBe(405);
    expect(postRes.headers.get("Allow")).toBe("GET, HEAD");
  });

  it("blocks path traversal and malformed paths", async () => {
    await seedDocs();
    await env.DOCS_BUCKET.put("secret.txt", "do-not-leak");

    const encodedTraversal = await fetchDocs("/stable/%2e%2e/secret.txt");
    expect([400, 404]).toContain(encodedTraversal.status);
    expect(await encodedTraversal.text()).not.toContain("do-not-leak");

    const rawTraversal = await fetchDocs("/stable/../secret.txt");
    expect([400, 404]).toContain(rawTraversal.status);
    expect(await rawTraversal.text()).not.toContain("do-not-leak");

    const backslashTraversal = await fetchDocs("/stable/..%5csecret.txt");
    expect(backslashTraversal.status).toBe(400);

    const malformedEncoding = await fetchDocs("/stable/%E0%A4%A");
    expect(malformedEncoding.status).toBe(400);
  });
});
