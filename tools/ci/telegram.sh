#!/usr/bin/env bash
# Telegram messages of telegram-alert.yml (see "One-time setup" in
# CONTRIBUTING.md). Needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.
#
# Usage: tools/ci/telegram.sh COMMAND
#
#   failure
#       Send the failed, timed out and cancelled jobs of this workflow run,
#       with links. Reads GITHUB_REPOSITORY, GITHUB_RUN_ID,
#       GITHUB_RUN_ATTEMPT, GITHUB_WORKFLOW, GITHUB_REF_NAME and GITHUB_SHA,
#       which GitHub Actions sets. Requires GH_TOKEN with actions: read.
#   test
#       Send a test message.

# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

# Send $1 (Telegram HTML). Does not use run, which would print the token.
send() {
  [ -n "${TELEGRAM_BOT_TOKEN:-}" ] || fail "The secret TELEGRAM_BOT_TOKEN is not set."
  [ -n "${TELEGRAM_CHAT_ID:-}" ] || fail "The secret TELEGRAM_CHAT_ID is not set."
  local response
  # The URL holds the token: pass it on stdin, not on the command line.
  response=$(curl -sS --retry 3 --max-time 30 --config - \
    --data-urlencode "chat_id=$TELEGRAM_CHAT_ID" \
    --data-urlencode "text=$1" \
    --data "parse_mode=HTML" \
    --data "disable_web_page_preview=true" \
    <<<"url = \"https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage\"") ||
    fail "Could not reach Telegram."
  if ! jq -e '.ok == true' >/dev/null 2>&1 <<<"$response"; then
    local desc
    desc=$(jq -r '.description // empty' 2>/dev/null <<<"$response") || desc=""
    fail "Telegram refused the message: ${desc:-$response}"
  fi
  echo "Sent to Telegram"
}

cmd_failure() {
  local url="https://github.com/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
  local jobs count
  # One line of HTML per job.
  jobs=$(gh api --paginate \
    "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/attempts/$GITHUB_RUN_ATTEMPT/jobs?per_page=100" \
    --jq '.jobs[]
      | select(.conclusion | IN("failure", "timed_out", "cancelled"))
      | "• <a href=\"\(.html_url)\">\(.name | @html)</a>"
        + if .conclusion == "failure" then "" else " (timed out or cancelled)" end')
  count=$(grep -c . <<<"$jobs" || true)
  # Telegram limits a message to 4096 characters.
  if [ "$count" -gt 20 ]; then
    jobs="$(head -n 20 <<<"$jobs")"$'\n'"and $((count - 20)) more"
  fi
  local repo workflow ref
  repo=$(jq -Rr @html <<<"$GITHUB_REPOSITORY")
  workflow=$(jq -Rr @html <<<"$GITHUB_WORKFLOW")
  ref=$(jq -Rr @html <<<"$GITHUB_REF_NAME")
  send "❌ <b>$repo: $workflow failed</b>
$ref at <code>${GITHUB_SHA:0:7}</code>

$jobs

<a href=\"$url\">Open the run</a>"
}

cmd_test() {
  local name
  name=$(jq -Rr @html <<<"${GITHUB_REPOSITORY:-$(basename "$root")}")
  send "✅ Test message from $name. Alerts are set up."
}

dispatch ${1+"$@"}
