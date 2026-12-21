#!/usr/bin/env bash
# Release steps of release-checks.yml and release-tag.yml (see "Releasing" in
# CONTRIBUTING.md). They read GITHUB_REF, GITHUB_SHA and GITHUB_REPOSITORY,
# which GitHub Actions sets; set them to try a step locally.
#
# Usage: tools/ci/release.sh COMMAND ARGS...
#
#   check VERSION REGISTRY [TESTPYPI]
#       Check that VERSION can be released from this commit to REGISTRY
#       (pypi, crates-io, or github-release): the run is on main, TESTPYPI is
#       not true, the tag v<VERSION> does not exist or is on this commit, the
#       registry does not have VERSION (skipped for github-release, since
#       wheels.yml and deb.yml upload to the same draft release), for pypi and
#       github-release the GitHub Release v<VERSION> is not already published
#       (a draft is allowed), and CI passed on the push of this commit to main
#       (with gh, which needs GH_TOKEN).
#   tag VERSION
#       Push the annotated tag v<VERSION> on this commit, or do nothing if it
#       already tags this commit.
#   github-release VERSION FILE...
#       Create a draft GitHub release v<VERSION> from the existing tag (with
#       generated notes) and upload FILE... to it if it does not exist yet, or
#       upload FILE... (replacing existing assets with the same name) if the
#       draft already exists. Fails if v<VERSION> is already published
#       (immutable). The draft is published manually on GitHub once all assets
#       are attached. Reads GITHUB_STEP_SUMMARY if set. Requires GH_TOKEN.
#   trigger
#       Validate inputs and release prerequisites upfront, then dispatch the
#       selected workflows (wheels.yml, deb.yml, rust.yml) on GITHUB_REF_NAME
#       using gh workflow run. Reads RELEASE, TESTPYPI, GITHUB_RELEASE_ONLY,
#       RUN_WHEELS, RUN_DEB, RUN_RUST, GITHUB_REPOSITORY, GITHUB_REF_NAME, and
#       GITHUB_STEP_SUMMARY. Requires GH_TOKEN with actions: write.
#
# VERSION may start with v.

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

# The commit that the tag v$1 points to on origin, or nothing.
tagged_commit() {
  # The last line is the commit, also for an annotated tag (v<version>^{}).
  git ls-remote origin "refs/tags/v$1^{}" "refs/tags/v$1" | awk 'END { print $1 }'
}

cmd_check() {
  local version=${1:?usage: release.sh check VERSION REGISTRY [TESTPYPI]}
  local registry=${2:?usage: release.sh check VERSION REGISTRY [TESTPYPI]}
  local testpypi=${3:-false}
  version=${version#v}
  [ "$GITHUB_REF" = refs/heads/main ] || fail "Run the release on main, not $GITHUB_REF."
  [ "$testpypi" = false ] || fail "Choose a release version or Publish to TestPyPI, not both."
  # The other publishing workflow may have tagged this commit already.
  local tagged
  tagged=$(tagged_commit "$version")
  if [ -n "$tagged" ] && [ "$tagged" != "$GITHUB_SHA" ]; then
    fail "The tag v$version already exists on another commit ($tagged)."
  fi
  local code
  case $registry in
    pypi)
      code=$(curl -sS -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/pyvegam/$version/json")
      [ "$code" = 404 ] || fail "pyvegam $version is already on PyPI (HTTP $code)." ;;
    crates-io)
      code=$(curl -sS -o /dev/null -w '%{http_code}' -A "vegam release workflow" \
        "https://crates.io/api/v1/crates/vegam/$version")
      [ "$code" = 404 ] || fail "vegam $version is already on crates.io (HTTP $code)." ;;
    github-release) ;;
    *) fail "Unknown registry $registry." ;;
  esac
  case $registry in
    pypi | github-release)
      local is_draft
      is_draft=$(gh release view "v$version" --repo "$GITHUB_REPOSITORY" --json isDraft --jq .isDraft 2>/dev/null || true)
      [ "$is_draft" != false ] ||
        fail "GitHub release v$version is already published (immutable); cannot upload more assets to it." ;;
  esac
  # PR runs can test a synthetic merge commit. Require the push to main.
  local passed
  passed=$(gh api --method GET "repos/$GITHUB_REPOSITORY/actions/workflows/ci.yml/runs" \
    -f branch=main -f event=push -f head_sha="$GITHUB_SHA" -f status=success --jq .total_count)
  [ "$passed" -gt 0 ] ||
    fail "CI has not passed on $GITHUB_SHA yet. Wait for it to pass on main, then run this again."
  echo "Ready to release $version from $GITHUB_SHA once the builds pass"
}

cmd_tag() {
  local version=${1:?usage: release.sh tag VERSION}
  version=${version#v}
  local tagged
  tagged=$(tagged_commit "$version")
  if [ "$tagged" = "$GITHUB_SHA" ]; then
    echo "v$version already tags $GITHUB_SHA"
    return
  elif [ -n "$tagged" ]; then
    fail "The tag v$version already exists on another commit ($tagged)."
  fi
  run git -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    tag -a "v$version" -m "vegam $version" "$GITHUB_SHA"
  run git push origin "refs/tags/v$version"
}

cmd_github_release() {
  local version=${1:?usage: release.sh github-release VERSION FILE...}
  shift
  [ $# -gt 0 ] || fail "Pass at least one file to upload."
  version=${version#v}
  local tag="v$version"
  local view_out
  if view_out=$(gh release view "$tag" --repo "$GITHUB_REPOSITORY" --json isDraft --jq .isDraft 2>&1); then
    if [ "$view_out" != true ]; then
      fail "GitHub release $tag is already published (immutable); cannot upload assets to it."
    fi
    run gh release upload "$tag" "$@" --repo "$GITHUB_REPOSITORY" --clobber
  else
    case $view_out in
      *"release not found"* | *"Release not found"* | *"HTTP 404"*)
        run gh release create "$tag" "$@" \
          --repo "$GITHUB_REPOSITORY" \
          --draft \
          --verify-tag \
          --title "vegam $version" \
          --generate-notes
        ;;
      *)
        fail "Failed to inspect GitHub release $tag: $view_out"
        ;;
    esac
  fi
  local url
  url=$(gh release view "$tag" --repo "$GITHUB_REPOSITORY" --json url --jq .url 2>/dev/null || true)
  if [ -z "$url" ]; then
    url="https://github.com/$GITHUB_REPOSITORY/releases"
  fi
  echo "Uploaded assets to draft GitHub release $tag ($url). Review the assets and release notes, then publish it to lock the immutable release."
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    printf 'Uploaded assets to draft GitHub release [`%s`](%s). Review the assets and release notes, then publish the release to finalize and lock it.\n' \
      "$tag" "$url" >>"$GITHUB_STEP_SUMMARY"
  fi
}

cmd_trigger() {
  local release=${RELEASE:-}
  local testpypi=${TESTPYPI:-false}
  local github_release_only=${GITHUB_RELEASE_ONLY:-false}
  local run_wheels=${RUN_WHEELS:-true}
  local run_deb=${RUN_DEB:-true}
  local run_rust=${RUN_RUST:-true}
  local ref=${GITHUB_REF_NAME:-main}

  if [ "$run_wheels" != true ] && [ "$run_deb" != true ] && [ "$run_rust" != true ]; then
    fail "Select at least one workflow (wheels, deb, or rust)."
  fi
  if [ "$github_release_only" = true ]; then
    if [ -z "$release" ] || [ "$testpypi" = true ] || [ "$run_wheels" != true ]; then
      fail "github_release_only requires release to be set, testpypi to be false, and wheels to be selected."
    fi
  fi
  if [ "$testpypi" = true ]; then
    if [ -n "$release" ] || [ "$run_wheels" != true ]; then
      fail "testpypi requires release to be empty (dry run) and wheels to be selected."
    fi
  fi

  run python3 tools/check_versions.py ${release:+--release "$release"}

  if [ -n "$release" ]; then
    if [ "$run_wheels" = true ]; then
      if [ "$github_release_only" = true ]; then
        cmd_check "$release" github-release false
      else
        cmd_check "$release" pypi false
      fi
    fi
    if [ "$run_rust" = true ]; then
      cmd_check "$release" crates-io false
    fi
    if [ "$run_deb" = true ] && [ "$run_wheels" != true ]; then
      cmd_check "$release" github-release false
    fi
  fi

  local started_at
  started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  local -a dispatched=()

  if [ "$run_wheels" = true ]; then
    run gh workflow run wheels.yml --repo "$GITHUB_REPOSITORY" --ref "$ref" \
      -f "release=$release" \
      -f "testpypi=$testpypi" \
      -f "github_release_only=$github_release_only"
    dispatched+=("wheels.yml|Wheels")
  fi
  if [ "$run_deb" = true ]; then
    run gh workflow run deb.yml --repo "$GITHUB_REPOSITORY" --ref "$ref" \
      -f "release=$release"
    dispatched+=("deb.yml|Debian packages")
  fi
  if [ "$run_rust" = true ]; then
    run gh workflow run rust.yml --repo "$GITHUB_REPOSITORY" --ref "$ref" \
      -f "release=$release"
    dispatched+=("rust.yml|Rust crate")
  fi

  sleep 3

  local summary="" entry wf label url
  if [ -n "$release" ]; then
    summary="### Dispatched release v${release#v} on \`$ref\`"$'\n\n'
  else
    summary="### Dispatched dry run on \`$ref\`"$'\n\n'
  fi
  for entry in "${dispatched[@]}"; do
    wf=${entry%%|*}
    label=${entry#*|}
    url=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow "$wf" --branch "$ref" \
      --event workflow_dispatch --created ">=$started_at" --limit 1 \
      --json url --jq '.[0].url // empty' 2>/dev/null || true)
    if [ -z "$url" ]; then
      url="https://github.com/$GITHUB_REPOSITORY/actions/workflows/$wf"
    fi
    summary+="- [${label}](${url}) (\`${wf}\`)"$'\n'
  done

  printf '%s' "$summary"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    printf '%s' "$summary" >>"$GITHUB_STEP_SUMMARY"
  fi
}

dispatch ${1+"$@"}
