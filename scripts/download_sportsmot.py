"""Download SportsMOT from the Hugging Face mirror (community upload).

I could not verify the file layout of the mirror, so run with --list first,
then download only what you need (football sequences) with --pattern.

  python scripts/download_sportsmot.py --list
  python scripts/download_sportsmot.py --pattern "splits_txt/*" --out data/sportsmot
  python scripts/download_sportsmot.py --pattern "*football*" --out data/sportsmot

The official dataset lives at https://github.com/MCG-NJU/SportsMOT. Check the
licence there and cite the paper (Cui et al., ICCV 2023) in your report. Do not
commit the data to your GitHub repo.
"""
import argparse

from huggingface_hub import list_repo_files, snapshot_download

REPO = "Lekim89/sportsmot"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list files in the repo and exit")
    ap.add_argument("--out", default="data/sportsmot")
    ap.add_argument("--pattern", action="append", help="glob to download (repeatable)")
    args = ap.parse_args()

    if args.list:
        files = list_repo_files(REPO, repo_type="dataset")
        print(f"{len(files)} files")
        for f in files[:200]:
            print(f)
        if len(files) > 200:
            print("... (truncated)")
        return

    path = snapshot_download(
        repo_id=REPO, repo_type="dataset", local_dir=args.out, allow_patterns=args.pattern
    )
    print("Downloaded to", path)


if __name__ == "__main__":
    main()
