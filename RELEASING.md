# Releasing brailleocr

`main` only changes through pull requests, and every release is a version tag on `main`.
Pushing the tag publishes the JS package, `@brailletools/brailleocr-web` (in `js/`), to npm and
creates a GitHub Release, so a tag and its npm version always mean the same code.

## Making a change

1. Branch from an up-to-date `main`: `git switch main && git pull && git switch -c my-change`.
2. Open a pull request. CI (`lint`, `test`) must pass before it can merge.
3. Merge the PR. Never push to `main` directly.

## Cutting a release

1. In a PR, bump the version in `js/package.json` (and `js/package-lock.json`, e.g. with
   `cd js && npm version 0.3.3 --no-git-tag-version`) and in `pixi.toml`, and merge it. Pre-1.0:
   bump the minor for features or breaking changes, the patch for fixes.
2. Tag the merge commit. The tag **must equal `v` + that version**:

   ```bash
   git switch main && git pull
   git log -1 --oneline            # confirm this is the merge commit you mean to release
   git tag v0.3.3
   git push origin v0.3.3
   ```

3. The **Release** workflow (`.github/workflows/release.yml`) checks the tag (format `vX.Y.Z`,
   matches both versions, the commit is on `main`), runs the JS tests, publishes to npm, and
   creates the GitHub Release. If a check fails, the workflow run says why. A version that's
   already on npm is skipped, so re-running the workflow is safe.

## npm trusted publishing

The workflow publishes with npm's trusted publishing: GitHub proves to npm which repo and
workflow is publishing, so no npm token is stored here and no 2FA prompt is needed. npm also
attaches a provenance statement linking each version to the workflow run that built it.

npm only allows a trusted publisher on a package that already exists, so the first version
(0.3.2) is published by hand **before its tag is pushed**, and then trusted publishing is set up
once by an owner of the `@brailletools` npm org:

```bash
cd js && npm publish            # first version only
npm trust github @brailletools/brailleocr-web --repo brailletools/brailleocr --file release.yml --allow-publish
```

(or on npmjs.com: package → Settings → Trusted Publisher → GitHub Actions). If the workflow
file is ever renamed, update the trusted publisher to match, or publishing will fail.

## Rolling a release out to webeditor

webeditor pins an exact version in its `package.json`. Once the new version is on npm, in a
webeditor PR run `pnpm add @brailletools/brailleocr-web@0.3.3 --save-exact` and commit
`package.json` and `pnpm-lock.yaml`.

The models aren't part of this package: they come from tagged releases of
[brailletools/dataset](https://github.com/brailletools/dataset), pinned separately in webeditor's
`dataset.version`.
