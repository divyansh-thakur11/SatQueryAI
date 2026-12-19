# Phase 5.12 Image Acquisition Blocker Report

**Date:** September 12, 2026
**Status:** `BLOCKED_ON_AUTHOR_RESOURCES`

This report documents the exhaustive search for the authentic raw image archive corresponding to the official Yuan-CDVQA dataset and establishes why the Phase 5.12 evaluation is currently blocked.

---

## 1. Official Sources Checked

The following official primary sources were comprehensively analyzed:

*   **Official Repository:** `https://github.com/YZHJessica/CDVQA`
*   **Official Paper:** *Change detection meets visual question answering* (IEEE TGRS, 2022) - arXiv ID 2112.06343v2
*   **Original SECOND Dataset:** *Semantic SEgmentation dataset for ChaNge Detection* (Yang et al., 2020)

## 2. Exhaustive Search Results

### A. Repository History Checked
We queried the official GitHub repository using the GitHub API for any hidden links to Google Drive or Baidu Cloud:
*   **Branches:** Only `main` exists. No hidden branches contain the images.
*   **Commits:** All 7 commits were reviewed (`095c2f5` to `cc58931`). Commits consist exclusively of README updates and JSON annotation uploads. No code or image archive links were committed.
*   **Issues:** The repository contains exactly 2 issues. Neither issue contains download links or developer responses providing access to the image archive.
*   **README:** Contains only the BibTeX citation. No dataset download instructions are provided.

### B. Paper & Supplement Checked
The official arXiv PDF (`2112.06343v2.pdf`) was downloaded and parsed. 
*   **Extracted Links:** The only URL in the entire paper is `https://github.com/YZHJessica/CDVQA`. 
*   **Text Search:** A full-text grep for `download`, `baidu`, `drive`, and `link` returned no results pointing to an image hosting service.
*   **Mentions of SECOND:** The paper explicitly states it uses the SECOND dataset ("change detection dataset SECOND [18] as the basic data to automatically generate a CDVQA dataset"). However, it does not provide an explicit link to a pre-cropped or curated version of the SECOND images matching the `Test_images.json` metadata (e.g., `07308.png`).

### C. Web Search for Candidate Archives
We searched GitHub and the general web for "SECOND change detection dataset" and "Semantic Segmentation dataset for Change Detection":
*   **Result:** The original SECOND dataset repo is not unambiguously identifiable via standard GitHub search as an officially maintained archive by Yang et al., and the CDVQA authors have not provided a direct link to the specific subset/crops they used. 
*   Candidate repos (e.g., `zhoujinghe2025/second_256`, `shixueheng/CovChange`) exist, but using them would violate the strict project provenance requirement.

## 3. Why Candidates Are Not Authentic

Even if the raw SECOND dataset (4,662 pairs) were located, we cannot verify it as the **authentic Yuan-CDVQA image archive** because:
1.  **Unverified Mapping:** The Yuan-CDVQA annotations refer to 968 unique PNG files (e.g., `07308.png`). Without the authors' explicit cross-reference mapping or their specific released image archive, downloading an arbitrary SECOND dataset mirror constitutes an "unverified substitute."
2.  **Strict Provenance:** The project directives strictly forbid fabricating URLs, downloading unverified substitutes, or mapping unrelated SECOND dataset downloads without proof that they contain the exact images referenced by Yuan-CDVQA.

## 4. Exact Remaining Blocker

**The official Yuan-CDVQA image archive is not publicly linked by the authors in their repository or paper.** 

Without the specific Google Drive / Baidu Cloud link from the authors, the 968 unique bi-temporal PNG files required by `Test_images.json` cannot be acquired. 

**Next Steps:**
*   To proceed with authentic inference, we must contact the authors (Zhenghang Yuan, Lichao Mou, Zhitong Xiong, Xiao Xiang Zhu) directly to request the Baidu / Google Drive link for the raw image archive. 
*   **Until this archive is acquired and verified, Phase 5.12 cannot proceed.** The checkpoint will remain labeled `synthetic_validation` and no official benchmark scores will be claimed.
