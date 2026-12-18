# PlantCare Dataset Expansion & Source Attribution Report (`v3.4`)

This report documents the curated `v3.4` corpus across **9 open, licensed public sources** (`1,804` field [89.8%] + `205` lab [10.2%] = **`2,009` verified real photographs**, **`1,988` source groups**), extending `v3.3` by removing `17` newly audited `train`/`val` defects while preserving the frozen `test` split (`n = 301`) untouched.

---

## 1. Summary of Sources, Licenses & Attribution

Every active image (`2,009`) and every excluded/rejected file is recorded in [`ml/dataset/source_manifest.json`](../ml/dataset/source_manifest.json).

| Source Dataset | Type | License | Attribution / Reference | Active Count (`v3.4`) |
| :--- | :--- | :--- | :--- | :---: |
| **PlantDoc** | Real-world / field (cropped) | **CC-BY-4.0** | Singh et al. (ACM CoDS-COMAD 2020, DOI `10.1145/3371158.3371196`), [`pratikkayal/PlantDoc-Dataset`](https://github.com/pratikkayal/PlantDoc-Dataset) | **1,512** |
| **DigiGreen (`Crop_Disease_Images`)** | Smallholder farmer field photos | **CC-BY-4.0** | Digital Green Farmer.Chat expert-annotated field photos, [`DigiGreen/Crop_Disease_Images`](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images) | **72** |
| **AppleLeaf9 (`Frogeye leaf spot`)** | Wild orchard leaf photos | **CC-BY-4.0** | Yang et al., *AppleLeaf9*, [`JasonYangCode/AppleLeaf9`](https://github.com/JasonYangCode/AppleLeaf9) *(Botryosphaeria obtusa foliar phase; field-filtered)* | **60** |
| **Grapevine Leaf Disease Portugal** | Vineyard field leaf photos | **CC-BY-4.0** | Douro & Vinho Verde Esca Complex field photos, [`Project-AgML/grapevine_leaf_disease_portugal`](https://huggingface.co/datasets/Project-AgML/grapevine_leaf_disease_portugal) | **40** |
| **GVLiD Grapevine Leaf Disease** | Vineyard field leaf photos | **CC-BY-4.0** | Maharashtra vineyard smartphone photos (`disease_type_metadata='Esca'`), [`Project-AgML/gvlid_grapevine_leaf_disease`](https://huggingface.co/datasets/Project-AgML/gvlid_grapevine_leaf_disease) | **20** |
| **Maize Imagery Dataset (Tanzania)** | Field maize leaf photos | **CC-BY-4.0** | Mduma & Mayo (*Data in Brief*, 2024, DOI `10.17632/fkw49mz3xs.1`), [`Project-AgML/maize_disease_classification`](https://huggingface.co/datasets/Project-AgML/maize_disease_classification) | **57** *(3 symptomatic removed)* |
| **Potato Leaf Disease Uncontrolled Env** | Outdoor farm field photos | **CC-BY-4.0** | Shabrina et al. (*Data in Brief*, 2024, DOI `10.1016/j.dib.2023.109955`), [`Project-AgML/potato_leaf_disease_classification`](https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification) | **43** *(2 paper-bg removed)* |
| **PlantVillage (`spMohanty`, newly fetched)** | Controlled laboratory leaf photos | **CC-BY-SA-3.0** | Mohanty et al. (*Frontiers in Plant Science*, 2016, DOI `10.3389/fpls.2016.01419`), [`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset) | **100** |
| **PlantVillage (existing repo subset)** | Controlled laboratory leaf photos | **CC-BY-SA-3.0** | Existing `leaf_0001.jpg`–`leaf_0005.jpg` per class retained from commit `74fc4ef` | **105** |
| **Cumulative Scientific & Leakage Exclusions** | Synthetic, mislabeled & non-equivalent diseases | Removed | `735` synthetic PIL + `31` `v3.1/v3.2` exclusions + `202` trimmed PV lab + `47` `v3.3` + **`17`** `v3.4` `train`/`val` exclusions | **−1,032** |
| **Total Verified Real Images** | **1,804 Field (89.8%) + 205 Lab (10.2%)** | — | **CC-BY-4.0 (attribution)** & **CC-BY-SA-3.0 (attribution + ShareAlike)** | **2,009** |

---

## 2. Per-Class Breakdown, Source Groups & Frozen Split Allocation (`v3.4`)

| Idx | Class Name | PlantDoc | DigiGreen | Field Expansion | Existing PV | New PV | Total Field | Total Lab | **Total Real** | Source Groups | Split (`Train / Val / Test`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | `apple_black_rot` | 0 | 0 | 60 *(AL9)* | 5 | 15 | 60 | 20 | **80** | 79 | 56 / 12 / 12 |
| 1 | `apple_cedar_apple_rust` | 87 | 0 | 0 | 5 | 0 | 87 | 5 | **92** | 86 | 64 / 14 / 14 |
| 2 | `apple_healthy` | 91 | 0 | 0 | 5 | 0 | 91 | 5 | **96** | 94 | 68 / 14 / 14 |
| 3 | `apple_scab` | 92 | 0 | 0 | 5 | 0 | 92 | 5 | **97** | 97 | 67 / 15 / 15 |
| 4 | `corn_common_rust` | 115 | 0 | 0 | 5 | 0 | 115 | 5 | **120** | 120 | 84 / 18 / 18 |
| 5 | `corn_healthy` | 0 | 11 | 57 *(TZ)* | 5 | 15 | 68 | 20 | **88** | 88 | 63 / 13 / 12 |
| 6 | `corn_northern_leaf_blight` | 180 | 3 | 0 | 5 | 0 | 183 | 5 | **188** | 186 | 131 / 28 / 29 |
| 7 | `grape_black_rot` | 60 | 0 | 0 | 5 | 12 | 60 | 17 | **77** | 75 | 54 / 11 / 12 |
| 8 | `grape_esca_black_measles` | 0 | 0 | 60 *(PT+GVLiD)* | 5 | 15 | 60 | 20 | **80** | 80 | 56 / 12 / 12 |
| 9 | `grape_healthy` | 69 | 0 | 0 | 5 | 6 | 69 | 11 | **80** | 79 | 56 / 12 / 12 |
| 10 | `pepper_bell_bacterial_spot` | 56 | 0 | 0 | 5 | 7 | 56 | 12 | **68** | 67 | 46 / 11 / 11 |
| 11 | `pepper_bell_healthy` | 60 | 1 | 0 | 5 | 13 | 61 | 18 | **79** | 79 | 55 / 12 / 12 |
| 12 | `potato_early_blight` | 87 | 8 | 0 | 5 | 0 | 95 | 5 | **100** | 99 | 70 / 15 / 15 |
| 13 | `potato_healthy` | 0 | 27 | 43 *(Shabrina)* | 5 | 15 | 70 | 20 | **90** | 89 | 62 / 14 / 14 |
| 14 | `potato_late_blight` | 93 | 8 | 0 | 5 | 0 | 101 | 5 | **106** | 105 | 75 / 16 / 15 |
| 15 | `tomato_bacterial_spot` | 83 | 0 | 0 | 5 | 0 | 83 | 5 | **88** | 88 | 61 / 14 / 13 |
| 16 | `tomato_early_blight` | 76 | 1 | 0 | 5 | 0 | 77 | 5 | **82** | 82 | 59 / 12 / 11 |
| 17 | `tomato_healthy` | 58 | 11 | 0 | 5 | 1 | 69 | 6 | **75** | 75 | 53 / 11 / 11 |
| 18 | `tomato_late_blight` | 99 | 2 | 0 | 5 | 0 | 101 | 5 | **106** | 104 | 74 / 16 / 16 |
| 19 | `tomato_septoria_leaf_spot` | 132 | 0 | 0 | 5 | 0 | 132 | 5 | **137** | 137 | 95 / 21 / 21 |
| 20 | `tomato_yellow_leaf_curl_virus` | 74 | 0 | 0 | 5 | 1 | 74 | 6 | **80** | 79 | 56 / 12 / 12 |
| **Total** | **21 Classes** | **1,512** | **72** | **220** | **105** | **100** | **1,804** | **205** | **2,009** | **1,988** | **1,405 / 303 / 301** |
