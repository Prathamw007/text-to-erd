#!/usr/bin/env python3
"""Fetch Tier 1 external Text-to-ER / Text-to-UML candidate datasets into isolated staging.

Staging root: `data/external_candidates/tier1_staging/`
Does NOT modify any existing training/validation/test datasets, benchmarks, or models.
"""

from __future__ import annotations

import json
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data" / "external_candidates" / "tier1_staging"
STAGING.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "text-to-erd-dataset-audit/1.0"}
TIMEOUT = 30

HF_CANDIDATES: list[dict[str, Any]] = [
    {"repo": "Celiadraw/text-to-mermaid", "kind": "mermaid", "search_terms": ["erDiagram"]},
    {"repo": "Celiadraw/text-to-mermaid-2", "kind": "mermaid", "search_terms": ["erDiagram"]},
    {"repo": "huytd189/pintora-instruct", "kind": "pintora", "search_terms": ["erDiagram"]},
    {"repo": "huytd189/pintora-edit-instruct", "kind": "pintora", "search_terms": ["erDiagram"]},
    {"repo": "martincousseau/mermaid-persona-queries", "kind": "mermaid", "search_terms": ["erDiagram", "entity"]},
    {"repo": "LaserOverrider/text2uml", "kind": "uml", "search_terms": []},
    {"repo": "ibivibiv/plantuml-training", "kind": "uml", "search_terms": ["class", "@startuml"]},
]


def _get_json(url: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code == 200:
            return 200, r.json()
        return r.status_code, r.text[:400]
    except Exception as exc:
        return -1, str(exc)


def _download_file(url: str, dest: Path, max_mb: float = 50.0) -> tuple[bool, str]:
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            cl = r.headers.get("Content-Length")
            if cl and int(cl) > max_mb * 1024 * 1024:
                return False, f"Skipped: size {int(cl)/(1024*1024):.1f}MB > {max_mb}MB cap"
            total = 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    total += len(chunk)
                    if total > max_mb * 1024 * 1024:
                        return False, f"Aborted: exceeded {max_mb}MB cap"
                    f.write(chunk)
        return True, f"{total} bytes"
    except Exception as exc:
        return False, str(exc)


def fetch_hf_candidate(spec: dict[str, Any]) -> dict[str, Any]:
    repo = spec["repo"]
    slug = "hf_" + repo.replace("/", "__")
    out_dir = STAGING / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    info: dict[str, Any] = {
        "source_id": slug,
        "platform": "huggingface",
        "repo": repo,
        "url": f"https://huggingface.co/datasets/{repo}",
        "kind": spec["kind"],
    }

    # Reuse already-fetched local metadata & data if present
    meta_file = out_dir / "hf_api_meta.json"
    size_file = out_dir / "hf_size.json"
    raw_dir = out_dir / "raw"
    rows_file = out_dir / "fetched_rows.jsonl"
    if meta_file.exists() and (rows_file.exists() or (raw_dir.exists() and any(raw_dir.iterdir()))):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        info["api_status"] = 200
        card_data = meta.get("cardData") or {}
        siblings = meta.get("siblings") or []
        info["license"] = card_data.get("license") or "UNSPECIFIED"
        info["gated"] = meta.get("gated", False)
        info["disabled"] = meta.get("disabled", False)
        info["last_modified"] = meta.get("lastModified")
        info["tags"] = meta.get("tags") or []
        info["files"] = [s.get("rfilename") for s in siblings if isinstance(s, dict)]
        info["has_readme"] = (out_dir / "README.md").exists()
        splits_meta = []
        total_rows = 0
        if size_file.exists():
            sz = (json.loads(size_file.read_text(encoding="utf-8")).get("size") or {})
            for sp in sz.get("splits") or []:
                splits_meta.append(
                    {
                        "config": sp.get("config"),
                        "split": sp.get("split"),
                        "num_rows": sp.get("num_rows", 0),
                        "num_bytes_parquet": sp.get("num_bytes_parquet_files", 0),
                    }
                )
                total_rows += int(sp.get("num_rows", 0))
        info["splits"] = splits_meta
        info["total_rows"] = total_rows
        info["downloaded_raw_files"] = (
            [f"{p.name} ({p.stat().st_size} bytes)" for p in sorted(raw_dir.iterdir())]
            if raw_dir.exists()
            else []
        )
        info["fetch_mode"] = "cached"
        info["fetched_row_count"] = (
            sum(1 for _ in rows_file.open("r", encoding="utf-8")) if rows_file.exists() else 0
        )
        return info

    # 1. Official HF API metadata
    st, meta = _get_json(f"https://huggingface.co/api/datasets/{repo}")
    info["api_status"] = st
    if st != 200 or not isinstance(meta, dict):
        info["error"] = f"HF API failed ({st}): {meta}"
        return info

    (out_dir / "hf_api_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    card_data = meta.get("cardData") or {}
    siblings = meta.get("siblings") or []
    info["license"] = card_data.get("license") or "UNSPECIFIED"
    info["gated"] = meta.get("gated", False)
    info["disabled"] = meta.get("disabled", False)
    info["last_modified"] = meta.get("lastModified")
    info["tags"] = meta.get("tags") or []
    info["files"] = [s.get("rfilename") for s in siblings if isinstance(s, dict)]

    # Fetch README.md for license/provenance verification
    ok_rm, _ = _download_file(
        f"https://huggingface.co/datasets/{repo}/resolve/main/README.md",
        out_dir / "README.md",
        max_mb=2.0,
    )
    info["has_readme"] = ok_rm

    # 2. Check splits & row counts via datasets-server
    st_sp, splits_resp = _get_json(
        "https://datasets-server.huggingface.co/size", params={"dataset": repo}
    )
    splits_meta: list[dict[str, Any]] = []
    total_rows = 0
    if st_sp == 200 and isinstance(splits_resp, dict):
        (out_dir / "hf_size.json").write_text(json.dumps(splits_resp, indent=2), encoding="utf-8")
        sz = splits_resp.get("size") or {}
        for sp in sz.get("splits") or []:
            splits_meta.append(
                {
                    "config": sp.get("config"),
                    "split": sp.get("split"),
                    "num_rows": sp.get("num_rows", 0),
                    "num_bytes_parquet": sp.get("num_bytes_parquet_files", 0),
                }
            )
            total_rows += int(sp.get("num_rows", 0))
    info["splits"] = splits_meta
    info["total_rows"] = total_rows

    # 3. Try downloading raw JSON/JSONL/CSV files directly if small and present
    direct_files = [
        fn
        for fn in info["files"]
        if fn and fn.lower().endswith((".json", ".jsonl", ".csv")) and not fn.startswith(".")
    ]
    downloaded_raw: list[str] = []
    for fn in direct_files[:6]:
        ok, msg = _download_file(
            f"https://huggingface.co/datasets/{repo}/resolve/main/{fn}",
            out_dir / "raw" / Path(fn).name,
            max_mb=30.0,
        )
        if ok:
            downloaded_raw.append(f"{fn} ({msg})")
    info["downloaded_raw_files"] = downloaded_raw

    # 4. Fetch rows cleanly via datasets-server (full fetch if <= 2000 rows; otherwise
    #    fetch ALL search matches for ER/UML terms + 200 general rows for full quality audit!)
    fetched_rows: list[dict[str, Any]] = []
    fetch_mode = "none"

    if splits_meta and not downloaded_raw:
        if total_rows <= 2500:
            fetch_mode = "full_rows_api"
            for sp in splits_meta:
                cfg, split_name, n_rows = sp["config"], sp["split"], int(sp["num_rows"])
                for offset in range(0, n_rows, 100):
                    st_r, r_data = _get_json(
                        "https://datasets-server.huggingface.co/rows",
                        params={
                            "dataset": repo,
                            "config": cfg,
                            "split": split_name,
                            "offset": offset,
                            "length": min(100, n_rows - offset),
                        },
                    )
                    if st_r == 200 and isinstance(r_data, dict):
                        for item in r_data.get("rows") or []:
                            fetched_rows.append(
                                {
                                    "_split": split_name,
                                    "_row_idx": item.get("row_idx"),
                                    **(item.get("row") or {}),
                                }
                            )
                    else:
                        break
                    time.sleep(0.05)
        else:
            # First search specifically for ER/UML terms via datasets-server /search
            fetch_mode = "search_plus_sample"
            seen_idx: set[tuple[str, int]] = set()
            for sp in splits_meta:
                cfg, split_name, n_rows = sp["config"], sp["split"], int(sp["num_rows"])
                # Sample first 100 rows for general dataset inspection
                st_s, s_data = _get_json(
                    "https://datasets-server.huggingface.co/rows",
                    params={
                        "dataset": repo,
                        "config": cfg,
                        "split": split_name,
                        "offset": 0,
                        "length": min(100, n_rows),
                    },
                )
                if st_s == 200 and isinstance(s_data, dict):
                    for item in s_data.get("rows") or []:
                        ridx = int(item.get("row_idx", -1))
                        if (split_name, ridx) not in seen_idx:
                            seen_idx.add((split_name, ridx))
                            fetched_rows.append(
                                {
                                    "_split": split_name,
                                    "_row_idx": ridx,
                                    "_fetch_tag": "sample",
                                    **(item.get("row") or {}),
                                }
                            )
                # Search for each target term (paginate up to 2,000 matching rows per term)
                for term in spec.get("search_terms") or []:
                    st_q, q_data = _get_json(
                        "https://datasets-server.huggingface.co/search",
                        params={
                            "dataset": repo,
                            "config": cfg,
                            "split": split_name,
                            "query": term,
                            "offset": 0,
                            "length": 100,
                        },
                    )
                    if st_q != 200 or not isinstance(q_data, dict):
                        continue
                    num_hits = int(q_data.get("num_rows_total", 0))
                    info.setdefault("search_hit_counts", {})[f"{split_name}:{term}"] = num_hits
                    for item in q_data.get("rows") or []:
                        ridx = int(item.get("row_idx", -1))
                        if (split_name, ridx) not in seen_idx:
                            seen_idx.add((split_name, ridx))
                            fetched_rows.append(
                                {
                                    "_split": split_name,
                                    "_row_idx": ridx,
                                    "_fetch_tag": f"search:{term}",
                                    **(item.get("row") or {}),
                                }
                            )
                    for offset in range(100, min(num_hits, 2000), 100):
                        st_q2, q_data2 = _get_json(
                            "https://datasets-server.huggingface.co/search",
                            params={
                                "dataset": repo,
                                "config": cfg,
                                "split": split_name,
                                "query": term,
                                "offset": offset,
                                "length": 100,
                            },
                        )
                        if st_q2 != 200 or not isinstance(q_data2, dict):
                            break
                        for item in q_data2.get("rows") or []:
                            ridx = int(item.get("row_idx", -1))
                            if (split_name, ridx) not in seen_idx:
                                seen_idx.add((split_name, ridx))
                                fetched_rows.append(
                                    {
                                        "_split": split_name,
                                        "_row_idx": ridx,
                                        "_fetch_tag": f"search:{term}",
                                        **(item.get("row") or {}),
                                    }
                                )
                        time.sleep(0.05)

    if fetched_rows:
        rows_path = out_dir / "fetched_rows.jsonl"
        rows_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in fetched_rows) + "\n",
            encoding="utf-8",
        )
    info["fetch_mode"] = fetch_mode
    info["fetched_row_count"] = len(fetched_rows)
    return info


def fetch_github_ilkaiser() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    slug = "github_IlKaiser__text2uml"
    out_dir = STAGING / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {
        "source_id": slug,
        "platform": "github",
        "repo": "IlKaiser/text2uml",
        "url": "https://github.com/IlKaiser/text2uml",
        "kind": "uml",
    }
    meta_path = out_dir / "github_meta.json"
    tree_path = out_dir / "github_tree.json"
    default_branch = "main"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        info["api_status"] = 200
    else:
        st, meta = _get_json("https://api.github.com/repos/IlKaiser/text2uml")
        info["api_status"] = st
        if st == 200 and isinstance(meta, dict):
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if isinstance(meta, dict):
        lic = (meta.get("license") or {}).get("spdx_id") or "UNSPECIFIED"
        info["license"] = lic
        info["description"] = meta.get("description")
        info["size_kb"] = meta.get("size")
        default_branch = meta.get("default_branch") or "main"

    if tree_path.exists():
        tree = json.loads(tree_path.read_text(encoding="utf-8"))
    else:
        st_t, tree_data = _get_json(
            f"https://api.github.com/repos/IlKaiser/text2uml/git/trees/{default_branch}",
            params={"recursive": "1"},
        )
        tree = (tree_data.get("tree") or []) if (st_t == 200 and isinstance(tree_data, dict)) else []
        if tree:
            tree_path.write_text(json.dumps(tree, indent=2), encoding="utf-8")

    info["total_tree_entries"] = len(tree)
    # Download README.md and dataset.zip directly via GitHub Blobs API (avoids raw.githubusercontent.com)
    downloaded: list[str] = []
    blob_targets = {"README.md", "LICENSE", "dataset.zip"}
    for entry in tree:
        path = str(entry.get("path") or "")
        if path not in blob_targets:
            continue
        dest = out_dir / "files" / path
        if dest.exists() and dest.stat().st_size > 0:
            downloaded.append(f"{path} (cached {dest.stat().st_size} bytes)")
            continue
        blob_url = entry.get("url")
        if not blob_url:
            continue
        try:
            r = requests.get(
                blob_url,
                headers={**HEADERS, "Accept": "application/vnd.github.raw+json"},
                stream=True,
                timeout=60,
            )
            if r.status_code == 200:
                dest.parent.mkdir(parents=True, exist_ok=True)
                total = 0
                with dest.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        total += len(chunk)
                        f.write(chunk)
                downloaded.append(f"{path} ({total} bytes)")
                if path.endswith(".zip"):
                    ext_dir = out_dir / "files" / "extracted_dataset"
                    ext_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(dest, "r") as zf:
                        zf.extractall(ext_dir)
        except Exception as exc:
            downloaded.append(f"ERR:{path}:{exc}")

    info["target_file_count"] = len(blob_targets)
    info["downloaded_files_count"] = len(downloaded)
    info["downloaded_files"] = downloaded
    return info


def fetch_zenodo_record(record_id: str, slug: str, file_filter: list[str] | None = None) -> dict[str, Any]:
    out_dir = STAGING / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {
        "source_id": slug,
        "platform": "zenodo",
        "record_id": record_id,
        "url": f"https://zenodo.org/records/{record_id}",
        "kind": "uml",
    }
    st, meta = _get_json(f"https://zenodo.org/api/records/{record_id}")
    info["api_status"] = st
    if st != 200 or not isinstance(meta, dict):
        info["error"] = f"Zenodo API failed ({st}): {meta}"
        return info

    (out_dir / "zenodo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    md = meta.get("metadata") or {}
    info["title"] = md.get("title")
    info["doi"] = meta.get("doi")
    info["license"] = (md.get("license") or {}).get("id") or "UNSPECIFIED"
    info["access_right"] = md.get("access_right")
    info["files"] = [
        {"key": f.get("key"), "size": f.get("size")} for f in (meta.get("files") or [])
    ]

    downloaded: list[str] = []
    for f in meta.get("files") or []:
        fname = str(f.get("key") or "")
        fsize = int(f.get("size") or 0)
        if file_filter and not any(pat.lower() in fname.lower() for pat in file_filter):
            continue
        if fsize > 40 * 1024 * 1024:
            downloaded.append(f"SKIPPED_LARGE:{fname} ({fsize/(1024*1024):.1f}MB)")
            continue
        furl = (f.get("links") or {}).get("self")
        if not furl:
            continue
        dest = out_dir / fname
        ok, msg = _download_file(furl, dest, max_mb=40.0)
        if ok:
            downloaded.append(f"{fname} ({msg})")
            if fname.lower().endswith(".zip"):
                ext_dir = out_dir / f"extracted_{Path(fname).stem}"
                ext_dir.mkdir(parents=True, exist_ok=True)
                try:
                    with zipfile.ZipFile(dest, "r") as zf:
                        zf.extractall(ext_dir)
                except Exception as exc:
                    downloaded.append(f"UNZIP_ERR:{fname}:{exc}")
        else:
            downloaded.append(f"ERR:{fname}:{msg}")
    info["downloaded_files"] = downloaded
    return info


def main() -> None:
    results: list[dict[str, Any]] = []

    for spec in HF_CANDIDATES:
        print(f"Fetching HF: {spec['repo']} ...")
        r = fetch_hf_candidate(spec)
        results.append(r)
        print(
            f"  -> status={r.get('api_status')} license={r.get('license')} "
            f"total_rows={r.get('total_rows')} fetched={r.get('fetched_row_count')} raw={r.get('downloaded_raw_files')}"
        )

    print("Fetching GitHub: IlKaiser/text2uml ...")
    r_gh = fetch_github_ilkaiser()
    results.append(r_gh)
    print(f"  -> status={r_gh.get('api_status')} license={r_gh.get('license')} files={r_gh.get('downloaded_files_count')}/{r_gh.get('target_file_count')}")

    print("Fetching Zenodo: 19599470 (Text2UML Golden UML Dataset) ...")
    r_z1 = fetch_zenodo_record("19599470", "zenodo_19599470_text2uml", file_filter=["dataset", "uml", "readme", "json", "csv"])
    results.append(r_z1)
    print(f"  -> status={r_z1.get('api_status')} license={r_z1.get('license')} files={r_z1.get('downloaded_files')}")

    # Also search Zenodo for Complexity-Levels UML Class Diagram experiment
    print("Searching Zenodo for Complexity-Levels UML Class Diagram record ...")
    found_z2 = False
    for q in ['"Complexity-Levels" "UML"', '"UML Class Diagram" "LLM"']:
        st_zs, zs_data = _get_json(
            "https://zenodo.org/api/records",
            params={"q": q, "size": 5},
        )
        if st_zs == 200 and isinstance(zs_data, dict):
            hits = (zs_data.get("hits") or {}).get("hits") or []
            for h in hits[:3]:
                rid = str(h.get("id"))
                title = str((h.get("metadata") or {}).get("title") or "")
                if rid == "19599470":
                    continue
                if "complexity" in title.lower() or "uml class diagram" in title.lower():
                    print(f"  Found Zenodo record {rid}: {title}")
                    r_z2 = fetch_zenodo_record(rid, f"zenodo_{rid}_complexity_uml", file_filter=None)
                    results.append(r_z2)
                    print(f"    -> license={r_z2.get('license')} files={r_z2.get('downloaded_files')}")
                    found_z2 = True
            if found_z2:
                break

    manifest_path = STAGING / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved fetch manifest to {manifest_path}")


if __name__ == "__main__":
    main()
