# Git, pull request and release workflow

Needs Git and the GitHub CLI (`gh auth login` once). Run from inside the `adrce` folder.

## One-time setup
    git init -b main
    git add .gitignore
    git commit -m "chore: initialize repository"
    gh repo create adrce --private --source=. --remote=origin --push

## Phase 1: pull request
    git switch -c phase-1/raw-baseline

    git add CMakeLists.txt include src
    git commit -m "feat: add dataset manager and raw scalar, SIMD and parallel kernels"
    git add cli tests
    git commit -m "feat: add CLI, benchmark harness and tests"
    git add README.md docs .github
    git commit -m "ci: add workflow and documentation"

    git push -u origin phase-1/raw-baseline
    gh pr create --base main --title "Phase 1: raw computation baseline" \
      --body "Dataset manager, raw kernels, CLI, benchmark harness, tests and CI."

## Phase 1: merge and release
Checks can take a few seconds to appear. Merge only when all pass.

    gh pr checks --watch
    gh pr merge --squash --delete-branch
    git switch main
    git pull
    git tag -a v0.1.0 -m "Phase 1: raw computation baseline"
    git push origin v0.1.0
    gh release create v0.1.0 --verify-tag --title "v0.1.0 - Raw baseline" --generate-notes

## Later phases
| Phase | Branch | Tag |
|---|---|---|
| 2 Representations | phase-2/representations | v0.2.0 |
| 3 Direct computation | phase-3/direct-kernels | v0.3.0 |
| 4 Measurement | phase-4/failure-map | v0.4.0 |
| 5 Cost model and selector | phase-5/selector | v0.5.0 |
| 6 Online re-encoding | phase-6/online-reencoding | v0.6.0 |
| 7 Comparison and release | phase-7/release | v1.0.0 |
| 8 RNS (optional) | phase-8/rns | v1.1.0 |

For each: start from an updated `main` (`git switch main && git pull`), create the branch, commit,
push, open the PR, then merge and tag as above. Fixes to a released phase get a patch tag (v0.1.1).
Phase 0 (prior work) can go in as a `docs/` pull request at any time.
