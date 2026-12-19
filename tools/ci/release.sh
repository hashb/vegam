#!/usr/bin/env bash
# Release steps of release-checks.yml and release-tag.yml (see "Releasing" in
# CONTRIBUTING.md). They read GITHUB_REF, GITHUB_SHA and GITHUB_REPOSITORY,
# which GitHub Actions sets; set them to try a step locally.
#
# Usage: tools/ci/release.sh COMMAND ARGS...
#
#   check VERSION REGISTRY [TESTPYPI]
#       Check that VERSION can be released from this commit to REGISTRY
#       (pypi or crates-io): the run is on main, TESTPYPI is not true, the
#       tag v<VERSION> does not exist or is on this commit, the registry does
#       not have VERSION, and CI passed on the push of this commit to main
#       (with gh, which needs GH_TOKEN).
#   tag VERSION
#       Push the annotated tag v<VERSION> on this commit, or do nothing if it
#       already tags this commit.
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
    *) fail "Unknown registry $registry." ;;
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

dispatch ${1+"$@"}
