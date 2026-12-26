#!/usr/bin/env bash
# Make an installed ESBMC run without Homebrew: copy every library it links,
# directly or not, into <prefix>/lib: bundle_macos_libraries.sh <prefix>
set -euo pipefail

prefix=$(cd "$1" && pwd)
mkdir -p "$prefix/lib"
copied=" "

outside_libraries() {
  otool -L "$1" | awk 'NR > 1 { print $1 }' |
    grep -vE '^(/usr/lib/|/System/|@executable_path/)' || true
}

# bundle <file> <folder the file came from>
bundle() {
  local file=$1 origin=$2 dependency name source
  local changes=()
  for dependency in $(outside_libraries "$file"); do
    name=$(basename "$dependency")
    [[ "$name" == "$(basename "$file")" ]] && continue
    case "$dependency" in
      @*) source="$origin/$name" ;;
      *) source="$dependency" ;;
    esac
    changes+=(-change "$dependency" "@executable_path/../lib/$name")
    if [[ "$copied" != *" $name "* ]]; then
      copied+="$name "
      cp -fL "$source" "$prefix/lib/$name"
      chmod u+w "$prefix/lib/$name"
      bundle "$prefix/lib/$name" "$(dirname "$source")"
    fi
  done
  # -id has no effect on an executable.
  install_name_tool -id "@executable_path/../lib/$(basename "$file")" \
    ${changes[@]+"${changes[@]}"} "$file"
  # Editing the load commands invalidates the signature arm64 requires.
  codesign --force --sign - "$file"
}

bundle "$prefix/bin/esbmc" "$prefix/bin"

for file in "$prefix/bin/esbmc" "$prefix"/lib/*.dylib; do
  left=$(outside_libraries "$file")
  if [[ -n "$left" ]]; then
    echo "$file still needs: $left" >&2
    exit 1
  fi
done
