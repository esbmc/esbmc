---
title: Releases
---

This is a guide on preparing and releasing new ESBMC versions.

> [!WARNING] Warning
>
> This guide is meant for developers of ESBMC with permissions for releasing new
> versions. It will not work if you don't have appropriate permissions.

To create a new ESBMC release on GitHub, follow these steps:

{{% steps %}}

### Create a Branch for the Release

Create a branch appropriately named for this release and switch to it. Start from
`master`, or from an older commit if the release must leave out recent changes;
then cherry-pick the fixes it needs. In this case:

```sh
git switch -c v8.1
```

### Update the Project Version

Update the project version by modifying `/CMakeLists.txt`. Specifically the
`VERSION` argument of the `project(ESBMC ...)` call (e.g. `VERSION 8.1.0`); CMake
derives `ESBMC_VERSION_MAJOR`, `ESBMC_VERSION_MINOR` and `ESBMC_VERSION_PATCH`
from it.

### Commit and Push to the Branch

Commit the changes and push them to the branch created earlier. Then submit a
PR. Name the commit appropriately, in this case `update: bump version to v8.1`.

```sh
git add CMakeLists.txt
git commit -m "update: bump version to v8.1"
git push
```

### Create the PR

> [!NOTE]
>
> You can also create the PR from the GitHub web interface.

Make sure to change the title and body to your version number.

```sh
gh pr create \
    --title "update: bump version to v8.1" \
    --body "Bump version to v8.1."
```

### Await PR to be Merged

Allow 2 other maintainers to review your PR as usual, approve and merge it.

### Tagging the Commit

Tag the commit that you tested, and name the tag after the version. If `master`
has moved on since then, tag the release branch and not the merge commit of the
PR, which also contains the newer changes. Versions 9.0.1 to 9.0.3 were tagged on
their release branches. In this case `v8.1`:

```sh
git tag v8.1
```

Push only this tag to origin:

```sh
git push origin v8.1
```

> [!IMPORTANT]
>
> Pushing a `v*` tag automatically triggers the
> [Release](https://github.com/esbmc/esbmc/actions/workflows/ci-release.yml)
> workflow ("Upload Release Asset"). It builds every platform and creates a
> **draft** GitHub release named after the tag (e.g. `ESBMC v8.1`), with the
> canonical `esbmc-linux.zip`, `esbmc-linux-armv8.zip`, `esbmc-windows.zip`,
> `esbmc-macos.zip` and `esbmc.info` assets already attached. You do **not**
> need to run the workflow manually, create the release by hand, or upload any
> artifacts yourself.

To try the release build first, run the workflow by hand on a branch other than
`master`: it builds and checks every platform but publishes nothing.

### Publish the Draft Release

Wait for the Release workflow to finish, then open the repository’s
[Releases](https://github.com/esbmc/esbmc/releases) page and find the draft
release the workflow created for your tag.

1. Confirm the attached assets are present: `esbmc-linux.zip`,
   `esbmc-linux-armv8.zip`, `esbmc-windows.zip`, `esbmc-macos.zip` and
   `esbmc.info`.
2. Adjust the title if needed — the draft is created as `ESBMC v8.1`, the
   form releases have used since v8.4 (v8.3 and earlier used "Release 8.3").
3. Replace the placeholder description with release notes describing the
   changes included in the new version.
4. Publish the release.

> [!TIP]
>
> You can use Claude or any other LLM to prepare the release description. To get
> the differences from the last tag, run
> `git log v8.0..master --oneline > /tmp/commits-for-release.txt` (in this case
> being `v8.0`) and let it write the notes from that.

{{% /steps %}}
