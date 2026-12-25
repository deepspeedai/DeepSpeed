#!/usr/bin/env bash
# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

die() {
    echo "::error::$*" >&2
    exit 1
}

require_master_commit() {
    git rev-list --first-parent "$2" | grep -Fx "$1" >/dev/null ||
        die "Commit $1 is outside the required first-parent history of master."
}

is_release_version() {
    [[ "$1" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]
}

next_patch_version() {
    python3 - "$1" <<'PY'
import sys

major, minor, patch = map(int, sys.argv[1].split('.'))
print(f'{major}.{minor}.{patch + 1}')
PY
}

require_version_only_child() {
    local child=$1 parent=$2 version=$3
    local expected_blob parent_mode child_mode
    expected_blob=$(printf '%s\n' "$version" | git hash-object --stdin)
    parent_mode=$(git ls-tree --format='%(objectmode)' "$parent" -- version.txt)
    child_mode=$(git ls-tree --format='%(objectmode)' "$child" -- version.txt)
    [[ "$(git show -s --format=%P "$child")" == "$parent" &&
        "$(git diff-tree --no-commit-id --name-only -r --ignore-submodules=none "$parent" "$child")" == version.txt &&
        "$parent_mode" =~ ^100(644|755)$ && "$child_mode" == "$parent_mode" &&
        "$(git rev-parse "$child:version.txt")" == "$expected_blob" ]] ||
        die "Commit $child must change only version.txt to $version."
}

resolve_target() {
    local target source_version version next_version event_commit master_tip
    event_commit=$(git rev-parse --verify "${GITHUB_SHA}^{commit}")
    case "$GITHUB_EVENT_NAME" in
        workflow_dispatch)
            [[ "$GITHUB_REF" == refs/heads/* ]] || die "Select a workflow branch for a manual release."
            master_tip=$(git rev-parse --verify 'refs/remotes/origin/master^{commit}')
            if [[ "$GITHUB_REF" == refs/heads/master ]]; then
                require_master_commit "$event_commit" "$master_tip"
                master_tip=$event_commit
            fi
            target=${REQUESTED_SHA:-$master_tip}
            [[ "$target" =~ ^[0-9a-fA-F]{40}$ ]] || die "Enter a full 40-character commit SHA."
            target=$(printf '%s' "$target" | tr 'A-F' 'a-f')
            require_master_commit "$target" "$master_tip"
            ;;
        push)
            target=$event_commit
            require_master_commit "$target" origin/master
            ;;
        *)
            die "Unsupported release event."
            ;;
    esac

    source_version=$(git show "$target:version.txt")
    is_release_version "$source_version" ||
        die "The target version.txt must contain a version in X.Y.Z form."
    version=$source_version
    if [[ "$GITHUB_EVENT_NAME" == workflow_dispatch ]]; then
        version=${REQUESTED_VERSION:-$source_version}
        is_release_version "$version" || die "Enter a release version in X.Y.Z form."
    fi
    if [[ "$GITHUB_EVENT_NAME" == push && "$GITHUB_REF" != "refs/tags/v$version" ]]; then
        die "The pushed tag must match version.txt at the tagged commit."
    fi
    next_version=$(next_patch_version "$version")
    printf 'sha=%s\nversion=%s\n' "$target" "$version" >> "$GITHUB_OUTPUT"
    {
        printf 'Release v%s from commit %s.\n' "$version" "$target"
        if [[ "$version" != "$source_version" ]]; then
            printf 'Source version.txt: %s. The build will create a version-only release commit.\n' "$source_version"
        fi
        printf 'Next patch version: %s.\n' "$next_version"
        printf '\nWorkflow commit %s.\n' "$event_commit"
    } >> "$GITHUB_STEP_SUMMARY"
}

build_sdist() {
    local source_dir="$RUNNER_TEMP/release-source"
    local venv="$RUNNER_TEMP/release-venv"
    local release_sha="$TARGET_SHA"
    local source_version source_date tree
    local bot_name='github-actions[bot]'
    local bot_email='41898282+github-actions[bot]@users.noreply.github.com'
    git worktree add --detach "$source_dir" "${TARGET_SHA}^{commit}"
    [[ "$(git -C "$source_dir" rev-parse HEAD)" == "$TARGET_SHA" ]] || die "Source commit changed."

    source_version=$(git show "$TARGET_SHA:version.txt")
    is_release_version "$RELEASE_VERSION" || die "The approved release version is invalid."
    if [[ "$source_version" != "$RELEASE_VERSION" ]]; then
        [[ "$GITHUB_EVENT_NAME" == workflow_dispatch ]] || die "Only manual releases can override version.txt."
        printf '%s\n' "$RELEASE_VERSION" > "$source_dir/version.txt"
        git -C "$source_dir" add -- version.txt
        tree=$(git -C "$source_dir" write-tree)
        source_date=$(git show -s --format=%cI "$TARGET_SHA")
        # Pin metadata to the source commit so a retry creates the same object.
        release_sha=$(
            GIT_AUTHOR_NAME="$bot_name" GIT_AUTHOR_EMAIL="$bot_email" GIT_AUTHOR_DATE="$source_date" \
                GIT_COMMITTER_NAME="$bot_name" GIT_COMMITTER_EMAIL="$bot_email" GIT_COMMITTER_DATE="$source_date" \
                git -C "$source_dir" -c i18n.commitEncoding=UTF-8 \
                commit-tree "$tree" -p "$TARGET_SHA" -m "Set release version $RELEASE_VERSION"
        )
        require_version_only_child "$release_sha" "$TARGET_SHA" "$RELEASE_VERSION"
        git -C "$source_dir" checkout --detach "$release_sha"
    fi

    python3 -m venv "$venv"
    "$venv/bin/python" -m pip install build
    (
        cd "$source_dir"
        DS_BUILD_OPS=0 DS_BUILD_STRING=" " "$venv/bin/python" -m build --sdist --outdir "$GITHUB_WORKSPACE/dist"
    )
    shopt -s nullglob
    local archives=("$GITHUB_WORKSPACE"/dist/*)
    [[ "${#archives[@]}" == 1 && "${archives[0]}" == "$GITHUB_WORKSPACE/dist/deepspeed-$RELEASE_VERSION.tar.gz" ]] ||
        die "Expected one source distribution for DeepSpeed $RELEASE_VERSION."
    printf 'sha=%s\n' "$release_sha" >> "$GITHUB_OUTPUT"
}

remote_tag_commit() {
    local ref="refs/tags/$1"
    git ls-remote origin "$ref" "$ref^{}" |
        awk -v ref="$ref" '$2 == ref { tag = $1 } $2 == ref "^{}" { peeled = $1 } END { print (peeled ? peeled : tag) }'
}

create_release() {
    local tag="v$RELEASE_VERSION"
    local release_sha="${RELEASE_SHA:-$TARGET_SHA}"
    local tagged_commit status release_state
    git fetch --no-tags origin refs/heads/master
    require_master_commit "$TARGET_SHA" FETCH_HEAD
    [[ "$(git show "$release_sha:version.txt")" == "$RELEASE_VERSION" ]] ||
        die "The build commit does not have release version $RELEASE_VERSION."
    if [[ "$release_sha" != "$TARGET_SHA" ]]; then
        [[ "$GITHUB_EVENT_NAME" == workflow_dispatch ]] || die "Only manual releases can use a version-only commit."
        require_version_only_child "$release_sha" "$TARGET_SHA" "$RELEASE_VERSION"
    fi

    status=$(curl --silent --show-error --max-time 30 --output /dev/null --write-out '%{http_code}' \
        "https://pypi.org/pypi/deepspeed/$RELEASE_VERSION/json")
    case "$status" in
        404) ;;
        200) die "DeepSpeed $RELEASE_VERSION already exists on PyPI." ;;
        *) die "Could not check PyPI for DeepSpeed $RELEASE_VERSION (HTTP $status)." ;;
    esac

    tagged_commit=$(remote_tag_commit "$tag")
    if [[ -n "$tagged_commit" && "$tagged_commit" != "$release_sha" ]]; then
        die "Tag $tag points to a different commit."
    fi

    release_state=$(
        gh api graphql -F query=@- \
            -f owner="${GITHUB_REPOSITORY%/*}" -f name="${GITHUB_REPOSITORY#*/}" -f tag="$tag" \
            --jq '.data.repository.release | if . == null then "missing" elif .isDraft or .isPrerelease then "unpublished" else "published" end' <<'GRAPHQL'
query($owner: String!, $name: String!, $tag: String!) {
  repository(owner: $owner, name: $name) {
    release(tagName: $tag) { isDraft isPrerelease }
  }
}
GRAPHQL
    )
    case "$release_state" in
        missing) ;;
        published)
            [[ "$GITHUB_EVENT_NAME" == push ]] || die "GitHub Release $tag already exists."
            ;;
        *) die "GitHub Release $tag is a draft or prerelease." ;;
    esac

    if [[ -z "$tagged_commit" && "$GITHUB_EVENT_NAME" == workflow_dispatch ]]; then
        git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push --no-follow-tags \
            origin "$release_sha:refs/tags/$tag"
        tagged_commit=$(remote_tag_commit "$tag")
    fi
    [[ "$tagged_commit" == "$release_sha" ]] || die "Tag $tag is missing or points to a different commit."

    if [[ "$release_state" == missing ]]; then
        gh release create "$tag" --repo "$GITHUB_REPOSITORY" --target "$release_sha" --verify-tag --generate-notes
    fi
    [[ "$(remote_tag_commit "$tag")" == "$release_sha" ]] || die "Tag $tag changed during release preparation."

}

merge_bump_pr() {
    local bump_dir="$RUNNER_TEMP/release-bump"
    local branch="AutoPR/$RELEASE_VERSION"
    local email="$GITHUB_ACTOR@users.noreply.github.com"
    local source_version master_version next_version master_sha head_sha
    local pr pr_number pr_fields base_ref base_sha head_ref remote_head cross_repo state mergeable attempt
    local squash_sha squash_parent
    git fetch --no-tags origin refs/heads/master
    master_sha=$(git rev-parse FETCH_HEAD)
    require_master_commit "$TARGET_SHA" "$master_sha"
    source_version=$(git show "$TARGET_SHA:version.txt")
    master_version=$(git show "$master_sha:version.txt")
    [[ "$master_version" == "$source_version" ]] ||
        die "master now has version $master_version. Check whether a manual bump PR is needed."

    next_version=$(next_patch_version "$RELEASE_VERSION")
    python3 - "$master_version" "$next_version" <<'PY' ||
import sys

current, next_patch = (tuple(map(int, version.split('.'))) for version in sys.argv[1:])
sys.exit(current >= next_patch)
PY
        die "The next patch $next_version would not advance master from $master_version."

    git worktree add --detach "$bump_dir" "$master_sha"
    cd "$bump_dir"
    printf '%s\n' "$next_version" > version.txt
    git add -- version.txt
    git -c user.name="$GITHUB_ACTOR" -c user.email="$email" commit --signoff -m "Bump version after $RELEASE_VERSION release"
    head_sha=$(git rev-parse HEAD)
    require_version_only_child "$head_sha" "$master_sha" "$next_version"

    # An empty lease requires a new branch, preserving any PR already under review.
    git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push --no-follow-tags \
        --force-with-lease="refs/heads/$branch:" origin "HEAD:refs/heads/$branch"
    pr=$(
        gh pr create --repo "$GITHUB_REPOSITORY" --base master --head "$branch" \
            --assignee "$GITHUB_ACTOR" \
            --title "Update version.txt after $RELEASE_VERSION release" \
            --body "Bump the patch version after the DeepSpeed $RELEASE_VERSION release."
    )
    printf 'Version bump pull request: %s\n' "$pr"
    pr_number=${pr##*/}
    [[ "$pr_number" =~ ^[1-9][0-9]*$ && "$pr" == "https://github.com/$GITHUB_REPOSITORY/pull/$pr_number" ]] ||
        die "Could not identify the new bump pull request."

    # GitHub may need a few seconds to determine mergeability for a new PR.
    for attempt in {1..5}; do
        pr_fields=$(
            gh pr view "$pr" --repo "$GITHUB_REPOSITORY" \
                --json baseRefName,baseRefOid,headRefName,headRefOid,isCrossRepository,state,mergeable \
                --jq '[.baseRefName, .baseRefOid, .headRefName, .headRefOid, .isCrossRepository, .state, .mergeable] | @tsv'
        )
        IFS=$'\t' read -r base_ref base_sha head_ref remote_head cross_repo state mergeable <<< "$pr_fields"
        [[ "$base_ref" == master && "$base_sha" =~ ^[0-9a-f]{40}$ &&
            "$head_ref" == "$branch" && "$remote_head" == "$head_sha" &&
            "$cross_repo" == false && "$state" == OPEN ]] ||
            die "The bump pull request differs from the expected change. Review $pr."
        [[ "$mergeable" == UNKNOWN && "$attempt" != 5 ]] || break
        sleep 2
    done
    [[ "$mergeable" == MERGEABLE ]] || die "The bump pull request is not mergeable. Review $pr."
    git fetch --no-tags origin refs/heads/master
    require_master_commit "$base_sha" FETCH_HEAD
    require_master_commit "$master_sha" "$base_sha"
    [[ "$(git rev-parse FETCH_HEAD:version.txt)" == "$(git rev-parse "$master_sha:version.txt")" ]] ||
        die "The version on master changed after the bump pull request was created. Review $pr."

    gh pr merge "$pr" --repo "$GITHUB_REPOSITORY" --admin --squash --match-head-commit "$head_sha"
    pr_fields=$(
        gh pr view "$pr" --repo "$GITHUB_REPOSITORY" --json baseRefName,headRefOid,state,mergeCommit \
            --jq '[.baseRefName, .headRefOid, .state, .mergeCommit.oid] | @tsv'
    )
    IFS=$'\t' read -r base_ref remote_head state squash_sha <<< "$pr_fields"
    [[ "$base_ref" == master && "$remote_head" == "$head_sha" && "$state" == MERGED &&
        "$squash_sha" =~ ^[0-9a-f]{40}$ ]] || die "Could not verify the squash merge of $pr."
    git fetch --no-tags origin refs/heads/master
    require_master_commit "$squash_sha" FETCH_HEAD
    squash_parent=$(git rev-parse "$squash_sha^")
    require_master_commit "$master_sha" "$squash_parent"
    require_version_only_child "$squash_sha" "$squash_parent" "$next_version"
    [[ "$(git rev-parse "$squash_parent:version.txt")" == "$(git rev-parse "$master_sha:version.txt")" ]] ||
        die "The squash merge changed an unexpected previous version. Review $pr."
}

case "$1" in
    resolve) resolve_target ;;
    build) build_sdist ;;
    release) create_release ;;
    bump) merge_bump_pr ;;
    *) die "Unknown release step." ;;
esac
