"""
upload_documents.py - put the checked policy wordings into a PRIVATE Hugging Face dataset, from which the
Space downloads them at start (space_documents.py).

    python upload_documents.py --dataset YOUR_NAME/health-insurance-wordings --dry-run   # show what would happen
    python upload_documents.py --dataset YOUR_NAME/health-insurance-wordings             # upload

Safety:
  * Only the listed wordings (a "checked" date in documents.json) are uploaded, and only if the file in
    documents/ is the very file that was checked (its SHA-256 is the one in documents.json). If any is
    missing or another file, nothing is uploaded.
  * The dataset is created PRIVATE; if it exists and is public, nothing is uploaded. The insurers' terms
    decide whether their PDFs may be passed on, so they are never public here: not on GitHub, not among
    the Space's files, not in a public dataset.
  * Uploading needs a token with WRITE access from `hf auth login` (or HF_DEPLOY_TOKEN), as for
    deploy_space.py. HF_TOKEN (the inference token) is never used for it.
"""
import argparse
import os
import sys

import deploy_space
import fetch_documents
import space_documents

CARD = """---
license: other
---

# Policy wordings for "Understand Your Health Insurance" (private)

The insurers' published policy wordings that the app lists, as checked (the SHA-256 of each file is in the
app's documents.json). Private: the Space downloads them at start; they are not to be passed on. Each
insurer's own address for its PDF is in documents.json.
"""


def files(list_path: str = fetch_documents.LIST, folder: str = fetch_documents.FOLDER) -> tuple[list, list]:
    """([(key, path)] to upload, [problems]): every listed wording must be here as the checked file."""
    ok, problems = [], []
    for d in space_documents.wanted(list_path):
        path = os.path.join(folder, f"{d['key']}.pdf")
        if not os.path.isfile(path):
            problems.append(f"{d['key']}: missing in {folder}/ (python fetch_documents.py)")
        elif space_documents._sha256(path) != d["sha256"]:
            problems.append(f"{d['key']}: {path} is not the checked file (documents.json: sha256 {d['sha256'][:12]})")
        else:
            ok.append((d["key"], path))
    return ok, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset id, e.g. YOUR_NAME/health-insurance-wordings")
    ap.add_argument("--dry-run", action="store_true", help="show what would be uploaded; change nothing")
    a = ap.parse_args(argv)
    ok, problems = files()
    if problems:
        print("STOP: nothing was uploaded.\n" + "\n".join("  " + p for p in problems))
        return 1
    print(f"{len(ok)} checked wordings for the private dataset {a.dataset}:")
    for key, path in ok:
        print(f"   {key}.pdf ({os.path.getsize(path) / 1e6:.2f} MB)")
    if a.dry_run:
        print("\nDry run: nothing was uploaded.")
        return 0

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
    token, src = deploy_space.deploy_token()
    if not token:
        print("No Hugging Face login found; nothing was uploaded. Run `hf auth login` with a Write token.")
        return 1
    api = HfApi(token=token)
    owner = a.dataset.split("/")[0]
    me = api.whoami()
    if me.get("name") != owner and owner not in [o.get("name") for o in me.get("orgs", [])]:
        print(f"STOP: you are logged in as {me.get('name')}, but the dataset belongs to {owner}; nothing was uploaded.")
        return 1
    try:
        try:
            if not api.repo_info(a.dataset, repo_type="dataset").private:
                print(f"STOP: the dataset {a.dataset} is PUBLIC; nothing was uploaded. Make it private on its "
                      "Settings page, or choose another name.")
                return 1
        except RepositoryNotFoundError:
            api.create_repo(a.dataset, repo_type="dataset", private=True)
            print(f"Created the private dataset {a.dataset}.")
        for key, path in ok:
            api.upload_file(path_or_fileobj=path, path_in_repo=f"{key}.pdf", repo_id=a.dataset, repo_type="dataset",
                            commit_message=f"{key}: the checked file")
        api.upload_file(path_or_fileobj=CARD.encode("utf-8"), path_in_repo="README.md", repo_id=a.dataset,
                        repo_type="dataset", commit_message="Card")
    except HfHubHTTPError as e:
        if getattr(e.response, "status_code", None) == 403:
            print(deploy_space.NOT_ALLOWED.format(src=src, repo=a.dataset))
            return 1
        raise
    print(f"\nDone: {len(ok)} files in https://huggingface.co/datasets/{a.dataset} (private).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
