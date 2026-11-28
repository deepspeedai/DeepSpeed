# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RELEASE = Path(__file__).resolve().parent
GH_STUB = r'''
import json
import os
from pathlib import Path
import subprocess
import sys

args = sys.argv[1:]
command = args[:2]
if command == ["api", "graphql"]:
    print(os.getenv("RELEASE_STATE", "missing"))
    sys.exit(int(os.getenv("RELEASE_LOOKUP_FAILURE", "0")))

log_path = Path(os.environ["TEST_GH_LOG"])
merge_result = log_path.with_suffix(".merged")
with open(log_path, "a") as log:
    print(json.dumps(args), file=log)


def git(*arguments):
    return subprocess.check_output(
        ["git", "--git-dir", os.environ["TEST_GIT_REMOTE"], *arguments], text=True
    ).strip()


def option(arguments, name):
    return arguments[arguments.index(name) + 1]


if command == ["release", "create"]:
    tag = git("rev-parse", f"refs/tags/{args[2]}^{{commit}}")
    assert tag == option(args, "--target"), args
    sys.exit(int(os.getenv("RELEASE_FAILURE", "0")))

url = "https://github.com/deepspeedai/DeepSpeed/pull/42"
if command == ["pr", "create"]:
    git("rev-parse", f"refs/heads/{option(args, '--head')}")
    print(url)
elif command in (["pr", "view"], ["pr", "merge"]):
    assert args[2] == url, args
    with open(log_path) as log:
        create, = [call for call in map(json.loads, log) if call[:2] == ["pr", "create"]]
    base = option(create, "--base")
    head = option(create, "--head")
    base_ref = f"refs/heads/{base}"
    base_sha = git("rev-parse", base_ref)
    head_sha = git("rev-parse", f"refs/heads/{head}")
    if command == ["pr", "view"]:
        if option(args, "--json") == "baseRefName,headRefOid,state,mergeCommit":
            print("\t".join((base, head_sha, "MERGED", merge_result.read_text())))
        else:
            reported_base = os.getenv("PR_BASE_SHA", base_sha)
            reported_head = os.getenv("PR_HEAD_SHA", head_sha)
            mergeable = os.getenv("PR_MERGEABLE", "MERGEABLE")
            print("\t".join((base, reported_base, head, reported_head, "false", "OPEN", mergeable)))
    else:
        assert option(args, "--match-head-commit") == head_sha, args
        assert "--admin" in args and "--squash" in args, args
        if concurrent_base := os.getenv("PR_MERGE_BASE_SHA"):
            git("update-ref", base_ref, concurrent_base, base_sha)
            base_sha = concurrent_base
        try:
            tree = git("merge-tree", "--write-tree", base_sha, head_sha).splitlines()[0]
        except subprocess.CalledProcessError as exc:
            sys.exit("Could not squash pull request: " + exc.output)
        merged = git("-c", "user.name=Test Merger", "-c", "user.email=merger@example.test",
                     "commit-tree", tree, "-p", base_sha, "-m", "Squash version bump")
        git("update-ref", base_ref, merged, base_sha)
        merge_result.write_text(merged)
else:
    sys.exit("Unexpected gh command: " + repr(args))
'''


class GitHubReleaseTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.repo = self.path / 'repo'
        self.remote = self.path / 'origin.git'
        self.bin = self.path / 'bin'
        self.bin.mkdir()
        self.env = {
            'PATH': f'{self.bin}:{Path(sys.executable).parent}:{os.environ["PATH"]}',
            'HOME': temp.name,
            'GIT_CONFIG_NOSYSTEM': '1',
            'GIT_ALLOW_PROTOCOL': 'file',
        }
        self.run_command('git', 'init', '--bare', '--initial-branch=master', self.remote, cwd=self.path)
        self.run_command('git', 'init', '--initial-branch=master', self.repo, cwd=self.path)
        self.git('config', 'user.name', 'Test Author')
        self.git('config', 'user.email', 'author@example.test')
        self.git('remote', 'add', 'origin', self.remote)
        self.target = self.commit_file('version.txt', '1.2.3\n')
        self.git('switch', '-c', 'feature')
        self.side = self.commit_file('feature.txt', 'feature\n')
        self.git('switch', 'master')
        self.git('merge', '--no-ff', 'feature', '-m', 'Merge reviewed feature')
        self.dispatch = self.git('rev-parse', 'HEAD')
        self.future = self.commit_file('version.txt', '1.2.4\n')
        self.git('push', 'origin', 'master')
        self.git('switch', '--detach', self.dispatch)
        self.output = self.path / 'output'
        self.gh_log = self.path / 'gh-log'
        self.env.update(
            GITHUB_ACTOR='octocat',
            GITHUB_EVENT_NAME='workflow_dispatch',
            GITHUB_OUTPUT=str(self.output),
            GITHUB_PATH=str(self.path / 'path'),
            GITHUB_REF='refs/heads/master',
            GITHUB_REPOSITORY='deepspeedai/DeepSpeed',
            GITHUB_SHA=self.dispatch,
            GITHUB_STEP_SUMMARY=str(self.path / 'summary'),
            GITHUB_WORKSPACE=str(self.repo),
            RELEASE_SHA=self.target,
            RELEASE_VERSION='1.2.3',
            RUNNER_TEMP=temp.name,
            TARGET_SHA=self.target,
            TEST_GH_LOG=str(self.gh_log),
            TEST_GIT_REMOTE=str(self.remote),
        )
        self.stub('curl', 'printf "%s" "${PYPI_STATUS:-404}"\n')
        self.stub('gh', f'exec "{sys.executable}" - "$@" <<\'PY\'\n' + GH_STUB + 'PY\n')

    def run_command(self, *args, cwd=None, env=None, check=True):
        return subprocess.run(args,
                              cwd=cwd or self.repo,
                              env={
                                  **self.env,
                                  **(env or {})
                              },
                              text=True,
                              capture_output=True,
                              check=check)

    def git(self, *args):
        return self.run_command('git', *args).stdout.strip()

    def commit_file(self, file_name, content):
        (self.repo / file_name).write_text(content)
        self.git('add', file_name)
        self.git('commit', '-m', f'Update {file_name}')
        return self.git('rev-parse', 'HEAD')

    def stub(self, command, script):
        path = self.bin / command
        path.write_text('#!/bin/sh\n' + script)
        path.chmod(0o755)

    def release(self, step, **env):
        return self.run_command('bash', RELEASE / 'github_release.sh', step, env=env, check=False)

    def gh_calls(self):
        if not self.gh_log.exists():
            return []
        return [json.loads(line) for line in self.gh_log.read_text().splitlines()]

    def assert_resolved(self, sha, version='1.2.3', **env):
        self.output.write_text('')
        result = self.release('resolve', **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_text().splitlines(), [f'sha={sha}', f'version={version}'])

    def assert_rejected(self, step, **env):
        result = self.release(step, **env)
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_dispatch_is_bounded_by_dispatch_time_master(self):
        self.assert_resolved(self.dispatch)
        self.assert_resolved(self.target, REQUESTED_SHA=self.target.upper())
        for bad in ('master', self.target[:12], 'f' * 40, self.side, self.future, self.target + '\n--other'):
            with self.subTest(value=bad):
                self.assert_rejected('resolve', REQUESTED_SHA=bad)
        self.assert_rejected('resolve', GITHUB_REF='refs/tags/v1.2.3')
        self.assert_rejected('resolve', GITHUB_SHA=self.side)

    def test_dispatch_resolves_optional_release_version(self):
        self.assert_resolved(self.dispatch, REQUESTED_VERSION='')
        self.assert_resolved(self.target, version='2.0.5', REQUESTED_SHA=self.target, REQUESTED_VERSION='2.0.5')
        for bad in (' 2.0.5', '2.0.5 ', 'v2.0.5', '02.0.5', '2.0', '2.0.5rc1', '2.0.5\n'):
            with self.subTest(value=bad):
                self.assert_rejected('resolve', REQUESTED_VERSION=bad)

    def test_branch_workflow_releases_master_source(self):
        self.git('switch', 'feature')
        workflow_sha = self.commit_file('version.txt', '9.9.9\n')
        branch = {'GITHUB_REF': 'refs/heads/feature', 'GITHUB_SHA': workflow_sha}
        self.assert_resolved(self.future, version='1.2.4', **branch)
        summary = Path(self.env['GITHUB_STEP_SUMMARY']).read_text()
        self.assertIn(workflow_sha, summary)
        self.assertIn(self.future, summary)
        self.assert_resolved(self.target, REQUESTED_SHA=self.target, **branch)
        self.assert_rejected('resolve', REQUESTED_SHA=workflow_sha, **branch)

    def test_tag_event_uses_tagged_commit_and_its_version(self):
        self.git('tag', '-a', 'v1.2.3', self.target, '-m', 'Legacy tag')
        tag_object = self.git('rev-parse', 'v1.2.3')
        self.assert_resolved(self.target,
                             GITHUB_EVENT_NAME='push',
                             GITHUB_REF='refs/tags/v1.2.3',
                             GITHUB_SHA=tag_object)
        self.assert_rejected('resolve', GITHUB_EVENT_NAME='push', GITHUB_REF='refs/tags/v1.2.4', GITHUB_SHA=tag_object)
        self.assert_rejected('resolve', GITHUB_EVENT_NAME='push', GITHUB_REF='refs/tags/v1.2.3', GITHUB_SHA=self.side)

    def test_dispatch_creates_tag_and_requests_generated_notes(self):
        result = self.release('release')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git('ls-remote', '--refs', 'origin', 'refs/tags/v1.2.3'),
                         f'{self.target}\trefs/tags/v1.2.3')
        release, = self.gh_calls()
        self.assertEqual(release[:3], ['release', 'create', 'v1.2.3'])
        self.assertEqual(release[release.index('--target') + 1], self.target)
        self.assertIn('--verify-tag', release)
        self.assertIn('--generate-notes', release)

    def test_tag_push_reuses_annotated_tag_and_rejects_missing_or_moved_tag(self):
        self.assert_rejected('release', GITHUB_EVENT_NAME='push')
        self.assertEqual(self.gh_calls(), [])
        self.git('tag', '-a', 'v1.2.3', self.target, '-m', 'Legacy tag')
        self.git('push', 'origin', 'refs/tags/v1.2.3')
        result = self.release('release', GITHUB_EVENT_NAME='push')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([call[:2] for call in self.gh_calls()], [['release', 'create']])
        self.gh_log.unlink()
        result = self.release('release', GITHUB_EVENT_NAME='push', RELEASE_STATE='published')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([call[:2] for call in self.gh_calls()], [])
        self.assert_rejected('release', GITHUB_EVENT_NAME='push', TARGET_SHA=self.dispatch, RELEASE_SHA=self.dispatch)
        self.assert_rejected('release', TARGET_SHA=self.dispatch, RELEASE_SHA=self.dispatch)

    def test_override_tags_the_version_only_commit_used_for_build(self):
        # Record the build's source SHA and version without requiring package downloads.
        self.stub(
            'python3', r'''
set -eu
[ "$1 $2" = "-m venv" ]
mkdir -p "$3/bin"
cat > "$3/bin/python" <<'BUILD_PYTHON'
#!/bin/sh
set -eu
case "$2" in
    pip) ;;
    build)
        version=$(cat version.txt)
        mkdir -p "$5"
        git rev-parse HEAD > "$5/deepspeed-$version.tar.gz"
        ;;
    *) exit 1 ;;
esac
BUILD_PYTHON
chmod +x "$3/bin/python"
''')
        result = self.release('build', RELEASE_VERSION='2.0.5')
        self.assertEqual(result.returncode, 0, result.stderr)
        line, = self.output.read_text().splitlines()
        artifact = self.repo / 'dist' / 'deepspeed-2.0.5.tar.gz'
        built_sha = artifact.read_text().strip()
        self.assertEqual(line, f'sha={built_sha}')
        self.assertEqual(self.git('rev-list', '--parents', '-n', '1', built_sha), f'{built_sha} {self.target}')
        self.assertEqual(self.git('diff', '--name-only', self.target, built_sha), 'version.txt')
        self.assertEqual(self.git('show', f'{built_sha}:version.txt'), '2.0.5')

        self.assert_rejected('release', RELEASE_VERSION='2.0.5')
        self.git('switch', '--detach', self.target)
        (self.repo / 'version.txt').write_text('2.0.5\n')
        self.git('add', 'version.txt')
        changed_source = self.commit_file('feature.txt', 'unreviewed change\n')
        self.assert_rejected('release', RELEASE_VERSION='2.0.5', RELEASE_SHA=changed_source)
        self.assertEqual(self.git('ls-remote', '--refs', 'origin', 'refs/tags/v2.0.5'), '')

        result = self.release('release', RELEASE_VERSION='2.0.5', RELEASE_SHA=built_sha)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git('ls-remote', '--refs', 'origin', 'refs/tags/v2.0.5'),
                         f'{built_sha}\trefs/tags/v2.0.5')
        release, = self.gh_calls()
        self.assertEqual(release[release.index('--target') + 1], built_sha)

    def test_release_errors_stop_before_upload(self):
        self.assert_rejected('release', PYPI_STATUS='200')
        self.assert_rejected('release', PYPI_STATUS='503')
        self.assert_rejected('release', TARGET_SHA=self.side, RELEASE_SHA=self.side)
        self.assert_rejected('release', RELEASE_STATE='published')
        self.assert_rejected('release', RELEASE_STATE='unpublished')
        self.assert_rejected('release', RELEASE_LOOKUP_FAILURE='1')
        self.assertEqual(self.gh_calls(), [])
        self.assert_rejected('release', RELEASE_FAILURE='1')

    def test_bump_skips_stale_master_and_existing_branch(self):
        self.assert_rejected('bump')
        self.assertEqual(self.gh_calls(), [])
        self.git('push', '--force', 'origin', f'{self.dispatch}:master')
        self.git('push', 'origin', f'{self.dispatch}:refs/heads/AutoPR/1.2.3')
        self.assert_rejected('bump')
        self.assertEqual(self.gh_calls(), [])
        self.assertEqual(self.git('ls-remote', 'origin', 'refs/heads/AutoPR/1.2.3'),
                         f'{self.dispatch}\trefs/heads/AutoPR/1.2.3')

    def test_bump_merges_only_next_patch_on_fresh_master(self):
        self.git('switch', 'master')
        current = self.commit_file('version.txt', '1.2.3\n')
        self.git('push', 'origin', 'master')
        self.git('switch', '--detach', self.dispatch)
        self.assert_merged_bump(current, '1.2.3', '1.2.4')

    def test_override_bumps_the_effective_release_version(self):
        current = self.fresh_master()
        self.assert_merged_bump(current, '2.0.5', '2.0.6')

    def fresh_master(self):
        self.git('push', '--force', 'origin', f'{self.dispatch}:master')
        return self.dispatch

    def assert_merged_bump(self, current, version, next_version):
        result = self.release('bump', RELEASE_VERSION=version)
        self.assertEqual(result.returncode, 0, result.stderr)
        branch = f'AutoPR/{version}'
        self.git('fetch', 'origin', f'refs/heads/{branch}')
        head = self.git('rev-parse', 'FETCH_HEAD')
        self.assertEqual(self.git('rev-list', '--parents', '-n', '1', head), f'{head} {current}')
        self.assertEqual(self.git('diff', '--name-only', current, head), 'version.txt')
        self.assertEqual(self.git('show', f'{head}:version.txt'), next_version)
        self.assertIn('Signed-off-by: octocat <octocat@users.noreply.github.com>',
                      self.git('log', '-1', '--format=%B', head))
        self.git('fetch', 'origin', 'master')
        self.assertEqual(self.git('rev-parse', 'FETCH_HEAD^'), current)
        self.assertEqual(self.git('rev-parse', 'FETCH_HEAD^{tree}'), self.git('rev-parse', f'{head}^{{tree}}'))
        pr, view, merge, merged_view = self.gh_calls()
        self.assertEqual(pr[:2], ['pr', 'create'])
        self.assertEqual(pr[pr.index('--base') + 1], 'master')
        self.assertEqual(pr[pr.index('--head') + 1], branch)
        self.assertEqual(pr[pr.index('--assignee') + 1], 'octocat')
        self.assertEqual(view[:3], ['pr', 'view', 'https://github.com/deepspeedai/DeepSpeed/pull/42'])
        self.assertEqual(merge[:3], ['pr', 'merge', view[2]])
        self.assertEqual(merge[merge.index('--match-head-commit') + 1], head)
        self.assertEqual(merged_view[:3], view[:3])

    def concurrent_master_commit(self, file_name, content):
        self.fresh_master()
        concurrent = self.commit_file(file_name, content)
        # Put the object on the remote without advancing master before the simulated race.
        self.git('push', 'origin', f'{concurrent}:refs/heads/concurrent')
        return concurrent

    def test_bump_preserves_unrelated_work_merged_concurrently(self):
        concurrent = self.concurrent_master_commit('unrelated.txt', 'concurrent work\n')
        result = self.release('bump', PR_MERGE_BASE_SHA=concurrent)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.git('fetch', 'origin', 'master')
        self.assertEqual(self.git('rev-parse', 'FETCH_HEAD^'), concurrent)
        self.assertEqual(self.git('diff', '--name-only', concurrent, 'FETCH_HEAD'), 'version.txt')
        self.assertEqual(self.git('show', 'FETCH_HEAD:version.txt'), '1.2.4')
        self.assertEqual(self.git('show', 'FETCH_HEAD:unrelated.txt'), 'concurrent work')

    def test_bump_preserves_master_and_pr_when_version_changes_concurrently(self):
        concurrent = self.concurrent_master_commit('version.txt', '1.2.9\n')
        result = self.release('bump', PR_MERGE_BASE_SHA=concurrent)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('CONFLICT', result.stderr)
        self.assertEqual(self.git('ls-remote', 'origin', 'refs/heads/master'), f'{concurrent}\trefs/heads/master')
        self.git('fetch', 'origin', 'refs/heads/AutoPR/1.2.3')
        self.assertEqual(self.git('rev-parse', 'FETCH_HEAD^'), self.dispatch)
        self.assertEqual(self.git('show', 'FETCH_HEAD:version.txt'), '1.2.4')

    def assert_bump_preserves_master(self, **env):
        current = self.fresh_master()
        self.assert_rejected('bump', **env)
        self.assertEqual([call[:2] for call in self.gh_calls()], [['pr', 'create'], ['pr', 'view']])
        self.assertEqual(self.git('ls-remote', 'origin', 'refs/heads/master'), f'{current}\trefs/heads/master')

    def test_bump_refuses_to_merge_with_changed_pr_head(self):
        self.assert_bump_preserves_master(PR_HEAD_SHA=self.target)

    def test_bump_refuses_to_merge_with_changed_pr_base(self):
        self.assert_bump_preserves_master(PR_BASE_SHA=self.future)

    def test_bump_refuses_to_merge_a_conflicting_pr(self):
        self.assert_bump_preserves_master(PR_MERGEABLE='CONFLICTING')


if __name__ == '__main__':
    unittest.main()
