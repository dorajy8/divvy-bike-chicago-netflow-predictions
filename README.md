<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
  <img alt="The University of Chicago, MS in Applied Data Science. ADSP 32014 course project." src=".github/assets/banner-light.png">
</picture>

# Project title

<!-- Keep the banner above. Below it, replace everything in angle brackets. This README is the first thing a recruiter reads, so write it for someone outside the course. -->

<One or two sentences: the question this project answers and why it matters.>

## Summary

<What you did, the main modeling approach, and the headline result. Write this last.>

## Team and contributions

<!-- At the end of the quarter, each team member adds their own line in their own pull request. -->

- **<Name>** ([@<github-username>](https://github.com/<github-username>)): <Two or three lines on your role and what you built.>

## Getting started

<How to set up the environment and run the project, step by step, on a fresh machine.>

## Data

Data files are never committed to this repository.
See [data/README.md](data/README.md) for where the data comes from and how to get it.

## Project structure

<The main folders and files, one line each.>

## Results

<Key figures, tables, and findings, with links to the notebooks or scripts that produce them.>

## About this project

This project started in Bayesian Machine Learning with Generative AI Applications (ADSP 32014), part of the Master of Science in Applied Data Science at the University of Chicago.

## Continuing your project

To keep working on this project in your own GitHub account, make a standalone copy with the full history instead of a fork.
Commits in a fork don't count on your GitHub profile, and copying only the files would erase who wrote what.

1. Create a new, empty repository in your account, without a README or license.
2. Run these commands, replacing the placeholders:

   ```sh
   git clone --bare https://github.com/uchicago-dsi-bayesianml/<this-repo>.git
   cd <this-repo>.git
   git push --mirror https://github.com/<your-username>/<new-repo>.git
   cd .. && rm -rf <this-repo>.git
   ```

3. At the top of your copy's README, add a line saying it started as this course project, with a link back to this repository.
   That link credits your teammates.

Issues, pull requests, and reviews stay here, so keep linking to this repository when you show the course work.
Only make your copy public if this repository has a license that allows it, or if every teammate agrees.
Never copy data that's covered by a data use agreement into your own account.
