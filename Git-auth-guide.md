# GitHub Authentication Setup (JupyterHub)

Steps to authenticate with GitHub from this JupyterHub environment using a Personal Access Token (PAT), so you can push/pull to our repo.

## 1. Generate a Personal Access Token

1. Go to [github.com/settings/tokens](https://github.com/settings/tokens)
2. Click **Generate new token** → **Generate new token (classic)**
3. Give it a descriptive name, e.g. `jupyterhub-math-ds-project`
4. Set an expiration (90 days is reasonable — you'll need to regenerate after it expires)
5. Under **Select scopes**, check:
   - `repo` (full control of private repositories)
6. Click **Generate token** at the bottom
7. **Copy the token immediately** — GitHub only shows it once. Store it somewhere safe (password manager recommended) until you've used it below.

## 2. Configure Git (if not already done)

In a JupyterHub terminal:

```bash
git config --global user.name "Your Name"
git config --global user.email "your_email@example.com"
```

## 3. Clone the repo using the token

If you haven't cloned yet:

```bash
git clone https://<YOUR_TOKEN>@github.com/aadib2/skin-lesion-classification.git
```

Replace `<YOUR_TOKEN>` with the PAT you copied.

**Note:** This embeds the token directly in the remote URL, which Git will store in `.git/config`. Don't commit or share this file, and don't paste the full command (with token) anywhere public.

## 4. If you already have the repo cloned

Update the existing remote to use the token instead of re-cloning:

```bash
git remote set-url origin https://<YOUR_TOKEN>@github.com/aadib2/skin-lesion-classification.git
```

## 5. Push and pull normally

Once the remote URL includes your token, regular Git commands work without prompting for credentials:

```bash
git add .
git commit -m "your commit message"
git push
```

## Notes

- If you get a `403` or authentication error, double check:
  - The token hasn't expired
  - You selected the `repo` scope when creating it
  - You're using the token in place of a password, not your GitHub password itself (GitHub no longer accepts password auth for Git operations)
- When your token expires, repeat step 1 and update the remote URL again with the new token (step 4).