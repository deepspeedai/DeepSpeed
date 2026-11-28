# Release DeepSpeed

## Request a release

Anyone with write access to `deepspeedai/DeepSpeed` can request a release.

1. In the upstream repository's **Actions** tab, open [Build and publish DeepSpeed release](https://github.com/deepspeedai/DeepSpeed/actions/workflows/release.yml).
2. Click **Run workflow** and leave the branch set to `master` to use the release workflow on `master`.
3. Leave the SHA field blank to publish the tip of `master` at the time you start the run. To publish an earlier commit, enter its full 40-character SHA from the first-parent history of `master`.
4. Leave the release version blank to use the selected commit's `version.txt`, or enter the version to publish in `X.Y.Z` format.
5. Click **Run workflow** to submit the request. Open the new run.

From the CLI, run `gh workflow run release.yml --repo deepspeedai/DeepSpeed`. Omitting `--ref` runs the workflow on the default branch, `master`. Add `-f target_sha=<full-commit-SHA>` to choose the source commit or `-f release_version=0.21.0` to publish a specific version. You can use both inputs together.

## Approve and publish

One of the required reviewers for `release-env` approves publication in the same run.

1. In the **Verify release target** summary, check the release version, the next patch version, the source commit, and the workflow commit that will run the release scripts.
2. At the deployment review prompt, click **Review deployments**, select **release-env**, then click **Approve and deploy**.

Approval starts a production release. If you override the version, the workflow creates a child of the selected source commit that changes only `version.txt`. It builds and tags the same commit, creates the GitHub Release with generated notes, then uploads the package to [PyPI](https://pypi.org/project/deepspeed/).

## After publication

After the PyPI upload succeeds, the workflow opens and merges a PR that sets `master`'s `version.txt` to the published version plus one patch. It uses the release account's administrator merge permission for this version-only PR. The deployment approval above is the final human step in a successful run.

Other changes can land on `master` while the PR is open. The squash merge preserves unrelated edits. A conflicting edit to `version.txt` leaves the PR open for review.

| Selected commit's `version.txt` | Release version input | Published version | Next version on `master` |
| --- | --- | --- | --- |
| `0.20.3` | Blank | `0.20.3` | `0.20.4` |
| `0.20.3` | `0.21.0` | `0.21.0` | `0.21.1` |

## If the run fails

Check the failed step, the tag's SHA, the [GitHub Release](https://github.com/deepspeedai/DeepSpeed/releases), and the version on PyPI before retrying. A manual run stops if the GitHub Release or PyPI version already exists.

If PyPI already has the version and only the bump step failed, check `version.txt` on `master` and look for an existing `AutoPR/<released-version>` branch or PR. If the automatic merge failed, the PR stays open. Review the change and merge it if the bump is still needed. If there is no PR, open one for the patch increment. The release is already public on PyPI.

## Release from a tag

Pushing a new `vX.Y.Z` tag on a commit containing this workflow also starts a release. The tag must point to a first-parent commit on `master` and match its `version.txt`. Approve the run in `release-env` as above. If publishing a stable GitHub Release created the tag, the workflow keeps its release notes.

## Use release scripts from another branch

To use a different version of the release workflow, select its upstream branch in **Run workflow**. With the SHA field blank, **Verify release target** selects the tip of `master` it fetches. Approval publishes that source to production PyPI using the selected branch's release scripts.
