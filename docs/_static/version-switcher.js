/* Runtime version switcher for versioned vegam docs (/stable/, /latest/, /vX.Y.Z/). */
(function () {
  "use strict";

  const PREFIX_RE = /^\/(stable|latest|v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\/(.*)$/;
  const VERSION_RE = /^(?:stable|latest|v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$/;

  function parseLocation() {
    if (window.location.protocol === "file:") return null;
    const match = PREFIX_RE.exec(window.location.pathname);
    if (!match) return null;
    return { currentPrefix: match[1], pagePath: match[2] };
  }

  function buildTargetUrl(prefix, pagePath) {
    return "/" + prefix + "/" + pagePath + window.location.search + window.location.hash;
  }

  function navigateToVersion(prefix, pagePath) {
    const fallbackUrl = "/" + prefix + "/";
    if (!pagePath) {
      window.location.assign(fallbackUrl);
      return;
    }
    const candidateUrl = buildTargetUrl(prefix, pagePath);
    fetch(candidateUrl, { method: "HEAD" })
      .then(function (response) {
        window.location.assign(response.ok ? candidateUrl : fallbackUrl);
      })
      .catch(function () {
        window.location.assign(fallbackUrl);
      });
  }

  function makeOption(value, label) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    return option;
  }

  function populateSelect(select, manifest, currentPrefix) {
    const entries = Array.isArray(manifest.versions) ? manifest.versions : [];
    const fragment = document.createDocumentFragment();
    const seen = new Set();

    const stable = typeof manifest.stable === "string" && VERSION_RE.test(manifest.stable) ? manifest.stable : null;
    if (stable) {
      fragment.appendChild(makeOption("stable", "stable (" + stable + ")"));
      seen.add("stable");
    }

    const latestEntry = entries.find(function (entry) {
      return entry && entry.name === "latest";
    });
    if (latestEntry || currentPrefix === "latest") {
      const label = latestEntry && typeof latestEntry.label === "string" ? latestEntry.label : "latest (main)";
      fragment.appendChild(makeOption("latest", label));
      seen.add("latest");
    }

    const releases = entries.filter(function (entry) {
      return entry && entry.kind === "release" && typeof entry.name === "string" && VERSION_RE.test(entry.name);
    });
    if (releases.length > 0) {
      const group = document.createElement("optgroup");
      group.label = "Releases";
      releases.forEach(function (entry) {
        const label = typeof entry.label === "string" ? entry.label : entry.name;
        group.appendChild(makeOption(entry.name, label));
        seen.add(entry.name);
      });
      fragment.appendChild(group);
    }

    if (!seen.has(currentPrefix)) {
      fragment.appendChild(makeOption(currentPrefix, currentPrefix));
    }

    select.textContent = "";
    select.appendChild(fragment);
    select.value = currentPrefix;
  }

  function renderBanner(manifest, loc) {
    const stable = typeof manifest.stable === "string" && VERSION_RE.test(manifest.stable) ? manifest.stable : null;
    if (!stable) return;

    const isLatest = loc.currentPrefix === "latest";
    const isOldRelease = loc.currentPrefix.startsWith("v") && loc.currentPrefix !== stable;
    if (!isLatest && !isOldRelease) return;

    const article = document.querySelector('article[role="main"]');
    if (!article || article.querySelector(".vegam-version-banner")) return;

    const banner = document.createElement("div");
    banner.className = "vegam-version-banner";
    banner.setAttribute("role", "note");

    if (isLatest) {
      banner.appendChild(document.createTextNode("You are viewing the unreleased development documentation ("));
      const code = document.createElement("code");
      code.textContent = "main";
      banner.appendChild(code);
      banner.appendChild(document.createTextNode("). Switch to the "));
    } else {
      banner.appendChild(document.createTextNode("You are viewing documentation for "));
      const oldCode = document.createElement("code");
      oldCode.textContent = loc.currentPrefix;
      banner.appendChild(oldCode);
      banner.appendChild(document.createTextNode(", which is not the latest release ("));
      const stableCode = document.createElement("code");
      stableCode.textContent = stable;
      banner.appendChild(stableCode);
      banner.appendChild(document.createTextNode("). Switch to "));
    }

    const link = document.createElement("a");
    link.href = buildTargetUrl("stable", loc.pagePath);
    link.textContent = isLatest ? "latest stable release (" + stable + ")" : "stable";
    link.addEventListener("click", function (event) {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      navigateToVersion("stable", loc.pagePath);
    });
    banner.appendChild(link);
    banner.appendChild(document.createTextNode("."));

    article.insertBefore(banner, article.firstChild);
  }

  function init() {
    const root = document.querySelector(".vegam-version-switcher");
    const select = document.getElementById("vegam-version-select");
    if (!root || !select) return;

    const loc = parseLocation();
    if (!loc) return;

    fetch("/versions.json", { cache: "no-cache" })
      .then(function (response) {
        if (!response.ok) return null;
        return response.json();
      })
      .then(function (manifest) {
        if (!manifest || typeof manifest !== "object") return;
        populateSelect(select, manifest, loc.currentPrefix);
        renderBanner(manifest, loc);
        select.addEventListener("change", function () {
          if (select.value && select.value !== loc.currentPrefix) {
            navigateToVersion(select.value, loc.pagePath);
          }
        });
      })
      .catch(function () {
        // Leave the static fallback option untouched when /versions.json is unavailable.
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
