# Task 14 — Pre-Launch Checklist (Human)

**Type:** Human decisions and actions — not an agent task.  
**Prerequisites:** Tasks 12 and 13 complete — CIFAR-10 node done, docs complete.  
**Blocks:** Going public.

---

## Overview

These are the remaining steps before making the repository public. Most require GitHub account actions or external registrar access that an agent cannot perform.

Complete them in order — the GitHub Pages step depends on the domain being registered.

---

## Step 1 — Licensor Name

Open `LICENSE`, `BUSL-FAQ.md`, and `CLA.md`. Replace every instance of `[LICENSOR NAME]` with your actual name or entity name.

Then commit:
```bash
git add LICENSE BUSL-FAQ.md CLA.md
git commit -m "Add licensor name to license files"
```

---

## Step 2 — BUSL Change Date

Once you have decided on a public launch date, open `LICENSE` and replace `[CHANGE DATE — fill in on first public release]` with the actual date 4 years from launch, in the format `YYYY-MM-DD`.

Example: if you launch on 2026-06-01, the change date is `2030-06-01`.

Commit this at the same time as or immediately after Step 1.

---

## Step 3 — Register `curriculumkit.dev`

Register the domain with any registrar. After registration, you will configure the DNS record once GitHub Pages is set up (Step 6).

Recommended registrars: Cloudflare Registrar (at-cost pricing), Namecheap, or Google Domains.

---

## Step 4 — GitHub Actions Secrets

The CLA bot workflow (`cla.yml`) requires a `PERSONAL_ACCESS_TOKEN` secret.

In the GitHub repo:
1. Settings → Secrets and variables → Actions → New repository secret
2. Name: `PERSONAL_ACCESS_TOKEN`
3. Value: a GitHub personal access token with `repo` scope (create at github.com/settings/tokens)

Without this, the CLA workflow will fail on every PR.

---

## Step 5 — CLA Assistant Configuration

1. Go to cla-assistant.io and sign in with GitHub
2. Connect it to `flipflop4/curriculumkit`
3. Point it at `CLA.md` in the repo root
4. Confirm the `signatures/cla.json` file path matches what's in `.github/workflows/cla.yml`

The CLA bot will now comment on every new contributor's first PR asking them to sign.

---

## Step 6 — GitHub Pages

1. In the GitHub repo: Settings → Pages → Source → Deploy from branch → `gh-pages`
2. Under "Custom domain": enter `curriculumkit.dev`
3. GitHub will add a `CNAME` file to the `gh-pages` branch automatically — do not add one manually to `main`
4. At your domain registrar, add a CNAME DNS record: `curriculumkit.dev` → `flipflop4.github.io`
5. Wait for DNS propagation (up to 48 hours, usually under 1 hour)
6. Enable "Enforce HTTPS" in the GitHub Pages settings once the certificate provisions

Trigger an initial docs deploy to create the `gh-pages` branch:
```bash
git push origin main
```
The `docs.yml` workflow runs on every push to `main` and deploys to GitHub Pages.

---

## Step 7 — Branch Protection

In GitHub repo: Settings → Branches → Add rule for `main`:

- [x] Require a pull request before merging
- [x] Require status checks to pass before merging — add `test` (from `ci.yml`)
- [x] Require branches to be up to date before merging
- [x] Do not allow bypassing the above settings

This ensures no code reaches `main` without passing CI and a review.

---

## Step 8 — Make Repository Public

Settings → General → Danger Zone → Change repository visibility → Public.

**Before clicking:** confirm all of the following:
- [ ] Licensor name filled in and committed
- [ ] BUSL change date filled in and committed
- [ ] `curriculumkit-sdk validate` passes on all three node specs (mnist, fashion, cifar10)
- [ ] `python -m pytest tests/` passes
- [ ] `mkdocs build --strict` passes
- [ ] GitHub Pages is resolving at `curriculumkit.dev` (or proceed without domain if not yet propagated)
- [ ] CLA Assistant is configured
- [ ] Branch protection is on `main`

---

## Step 9 — Announce

Write a brief launch post. It should:
- Open with the `curriculum.run()` code example — same as the README
- Explain what curriculumkit is and what problem it solves (2–3 sentences)
- Link to the getting-started guide
- Link to the node registry
- Invite contributions with a specific ask: "We're looking for contributors to add nodes in the text and audio modalities. See the contributing guide."

Suggested venues: a personal blog post, a short post on X/Twitter, a Hacker News "Show HN" (these perform well for genuinely open infrastructure projects).

---

## Post-Launch Monitoring

For the first week after going public:
- Watch GitHub Issues for confusion about the BUSL licence — the BUSL-FAQ.md should handle most questions, but be ready to clarify
- Watch for PRs that skip the CLA — the bot should catch these, but verify it's working on the first PR
- Check GitHub Actions for any CI failures on the main branch after the visibility change
