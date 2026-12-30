# Release runbook

GitHub Actions checks the supported Python versions, runs the Node.js tests, audits dependencies, and builds the PyPI and npm artifacts. The package job installs the wheel and npm tarball into fresh environments and exercises the packaged client against the installed server. The release workflow publishes those verified artifacts and attaches them to the GitHub release.

## One-time registry setup

1. In GitHub, create the `pypi` and `npm` deployment environments for `arastuthakur/dibidb` and restrict deployments to release tags such as `v1.0.0`. Restrict creation of release tags to maintainers and protect the default branch.
2. Add a pending Trusted Publisher for `dibidb` in your PyPI account's **Publishing** settings. Use GitHub owner `arastuthakur`, repository `dibidb`, workflow filename `release.yml`, and environment `pypi`. For a project you already own, add the same publisher in its project settings. [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
3. For the first npm release, download the `npm-distribution` artifact from the tagged release run's package job. The npm publish job will need an initial owner-published version when the package name is new. Sign in to npm as the package owner and publish that tarball with account 2FA. Rerun the failed npm job so it verifies the live package matches the artifact. [npm first publication](https://docs.npmjs.com/creating-and-publishing-unscoped-public-packages/)

   ```bash
   npm login
   npm publish ./dibidb-1.0.0.tgz --access public
   ```

4. In the npm package settings, add GitHub owner `arastuthakur`, repository `dibidb`, workflow filename `release.yml`, environment `npm`, and permission to run `npm publish`. Configure this publisher close to the first automated npm release because new configurations can expire before their first successful use. Use OIDC for subsequent publishes. [npm Trusted Publishing](https://docs.npmjs.com/trusted-publishers/)

### First release with local tokens

If a Trusted Publisher has yet to be configured, publish the exact artifacts from the tagged run using an authorized registry token. The ignored local `.env` can hold a PyPI upload token under `PYPI` and an npm publish token under `NPM`. Read the file as data and pass the values only to the respective upload processes. Twine uses `TWINE_USERNAME=__token__` and `TWINE_PASSWORD`. npm uses an npm configuration whose registry auth entry references `NODE_AUTH_TOKEN`. [PyPI token documentation](https://docs.pypi.org/publishing/publishing-to-pypi/#using-an-api-token) · [npm token documentation](https://docs.npmjs.com/getting-started/working_with_tokens/)

Once the registry uploads are live, rerun the failed publish jobs. They compare the registry hashes with the artifacts from that run before the workflow creates the GitHub release. Configure Trusted Publishing on both registries for future tagged releases.

## Cut a release

1. Set the same stable version in `dibidb/__init__.py`, `npm/package.json`, and `npm/package-lock.json`. From `npm/`, `npm version <version> --no-git-tag-version` updates both npm files. Confirm the version with `python scripts/check_versions.py --tag v1.0.0`, substituting the intended tag.
2. Merge the release commit into `main` after CI passes. Create an annotated `vMAJOR.MINOR.PATCH` tag on that commit and push the tag.
3. Watch the GitHub release run. If one registry job succeeds and the other fails, fix the failing setup and rerun failed jobs on the same workflow run so they reuse its verified artifacts. Published versions are immutable.
4. Confirm the expected version with `python -m pip index versions dibidb` and `npm view dibidb version`. The GitHub release is created after both publish jobs succeed.

## Build locally

```bash
python -m pip install build twine
python -m build --outdir dist/python
python -m twine check --strict dist/python/*
mkdir -p dist/npm
npm pack --pack-destination dist/npm ./npm
python scripts/smoke_packages.py dist/python/*.whl dist/npm/*.tgz
```
