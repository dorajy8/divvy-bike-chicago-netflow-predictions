# How we work

This repository is your group's project for the quarter.
Course staff review each person's contributions through their pull requests, reviews, and commits, alongside a peer evaluation.
The practices below make sure your work is credited to you.

## Before your first commit

Your commits count only if they use an email address that's on your GitHub account.
Check the one git is using:

```sh
git config user.email
```

If it isn't listed under [Settings → Emails](https://github.com/settings/emails), add it there, or set git to use your GitHub no-reply address shown on that page:

```sh
git config --global user.email "<your no-reply address>"
```

Commits made with an unlisted address, like `name@MacBook.local`, show up without your name and aren't counted as yours.

## Making changes

Nobody pushes directly to `main`.
Every change goes through a pull request that a teammate approves.

1. Create a branch for your change: `git switch -c short-description`.
2. Commit and push your branch, then open a pull request on GitHub.
3. Fill in the pull request description.
   It's your explanation of your own work, and it stays with the project.
4. Ask a teammate to review.
   Their approval is required before merging, and a new push needs a new approval.
5. Merge, and GitHub deletes the branch.
   The pull request itself stays forever.

Reviewing your teammates' pull requests counts too, so review thoughtfully.

## Working together

When you write code together, credit everyone who worked on it by adding a line for each co-author at the end of the commit message:

```
Co-authored-by: Name <their-github-email@example.com>
```

## Notebooks

Clear notebook outputs before committing.
Outputs make small changes look huge, and they can leak data.
A check runs on every pull request and fails if any notebook still has outputs.

- In Jupyter or VS Code, use "Clear All Outputs" and save before committing.
- Or clear one file from the command line: `jupyter nbconvert --clear-output --inplace notebook.ipynb`.
- Or install [nbstripout](https://github.com/kynan/nbstripout) once in your copy of the repo with `nbstripout --install`, and git clears outputs for you on every commit.

## Data and secrets

Never commit data files, API keys, passwords, or tokens.
Git ignores the `data/` folder and `.env` files for this reason.
If you commit a key by mistake, tell course staff right away and revoke the key.
Deleting it from the repository isn't enough, because it stays in the history.

## At the end of the quarter

Course staff will give the repository its final, descriptive name and make it read-only.
If every member of your group agrees, it will also be made public so you can show it to recruiters.
Before then, add your line to the "Team and contributions" section of the README in your own pull request.
