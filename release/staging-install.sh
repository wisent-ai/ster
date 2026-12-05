#!/bin/sh
# Staging installer of a Wisent program release (staging.install of
# .wisent-release.json): installs the candidate into the staging account
# ($HOME) whole, as the release archive the delivery worker names lays it
# out, under $HOME/.local/lib/<product>, so a program finds the files staged
# beside it as an installed copy does. It runs nothing and touches nothing of
# the host.
set -eu

: "${WISENT_RELEASE_ARCHIVE:?the delivery worker names the release archive in WISENT_RELEASE_ARCHIVE; run this through stado release stage}"
: "${WISENT_PRODUCT:?the delivery worker names the product in WISENT_PRODUCT; run this through stado release stage}"
: "${HOME:?HOME names no account to stage into}"

installed="$HOME/.local/lib/$WISENT_PRODUCT"
rm -rf "$installed"
mkdir -p "$installed"
tar -xzf "$WISENT_RELEASE_ARCHIVE" -C "$installed"
printf 'staged %s in %s\n' "$WISENT_PRODUCT" "$installed"
