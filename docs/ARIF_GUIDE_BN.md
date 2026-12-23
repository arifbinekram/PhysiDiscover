# ARIF GUIDE (বাংলা) — PhysiDiscover, Group 2 (Baselines)

ফোনে পড়ার মতো ছোট ছোট অংশে লেখা। Project দেখানো: **৭ Dec 2026**।

> সব সংখ্যা `results/` থেকে নেওয়া (পুরো grid, ৫টা seed)। নিজের laptop-এ grid আবার চালালে MLP-র সংখ্যা সামান্য বদলাতে পারে; তখন `results/FINDINGS.md` থেকে নতুন সংখ্যা নিও।

---

## 1. ৩০ সেকেন্ডে পুরো কাজ

- Group 1 জানা physics law থেকে data বানিয়েছে: ৫টা law → ৭টা dataset → **১৮টা target**, প্রতিটা ৪টা noise level-এ।
- Group 3 (GP) শুধু data দেখে equation খুঁজবে।
- আমার কাজ (Group 2): একই data-য় তিনটা সাধারণ ML model (LR, DT, MLP) চালানো, যাতে GP-র সাথে তুলনা করা যায়।
- মূল প্রশ্ন: model কি শুধু training range-এর ভেতরে ভালো, নাকি বাইরেও (extrapolation)?
- আগের draft data (newton, hooke ...) বাদ দেওয়া হয়েছে; এখন সবকিছু Group 1-এর data-য় চলে।

## 2. চিহ্নগুলো আগে চিনে নাও

| চিহ্ন | মানে |
|---|---|
| g1, g2, g3 | তিনটা force-এর শক্তি (coupling): g1 = hypercharge, g2 = weak, g3 = strong |
| mu | energy (GeV-এ) |
| MZ | Z boson-এর mass = 91.19 GeV (শুরুর energy) |
| t = ln(mu/MZ) | energy-র মাপ; MZ-তে t = 0, 10¹⁷ GeV-এ t ≈ 34.5 |
| β (beta) = dg/dt | energy বাড়লে g কত দ্রুত বদলায় |
| α (alpha) = g²/(4π) | force-এর শক্তির আরেক রূপ; 1/α তার উল্টো |
| b1, b2, b3 | প্রতিটা force-এর একটা নির্দিষ্ট সংখ্যা (SM আর MSSM-এ আলাদা) |
| yt | top quark-এর Yukawa coupling |
| x, y | prey (শিকার) আর predator (শিকারি)-এর সংখ্যা |

Code-এর column নাম: β1 = `beta1`, 1/α1 = `alpha_inv1`, βyt = `beta_yt`, dx/dt = `dxdt`।

## 3. Group 1-এর ৫টা law (এক লাইনে)

```
Law 1  β1 = b1 · g1³ / (16π²)                         one-loop, SM আর MSSM (β2, β3 একইভাবে)
Law 2  1/α1(t) = 1/α1(MZ) − b1 · t / (2π)              t-এর সরলরেখা! SM আর MSSM
Law 3  β1 = g1³/(16π²) · [b1 + (B11·g1² + B12·g2² + B13·g3²)/(16π²)]   two-loop, SM
Law 4  βyt = yt/(16π²) · (4.5·yt² − 8·g3² − 2.25·g2² − 0.85·g1²)       SM
Law 5  dx/dt = 1.1·x − 0.4·x·y ,  dy/dt = 0.1·x·y − 0.4·y              biology control
```

- Law 3-এর বাড়তি two-loop অংশ মোট মানের মাত্র ~1%; 5–10% noise-এর নিচে চাপা পড়ে যায়।
- ছবিতে physics দেখতে: Group 1-এর `figures/running_couplings_SM_vs_MSSM.png` (MSSM-এ তিনটা লাইন প্রায় এক বিন্দুতে মেলে)।

![running couplings](../figures/running_couplings_SM_vs_MSSM.png)

## 4. Data-র নিয়ম

- প্রতিটা file: input (নির্ভুল), target (noisy, **train-এর জন্য**), `target_true` (noise ছাড়া, **শুধু মাপার জন্য**), `split`।
- split: `train` 70%, `val` 15%, `test` 15% (সব training range-এর **ভেতরে**), আর `extrap` (range-এর **বাইরে**)।
- Train row: law2-এ 168, বাকিগুলোতে 700।
- Noise গুণ আকারে: `y = ytrue × (1 + noise × N(0, 1))`; 5% noise মানে প্রতিটা মানে ~5% ভুল।
- একই dataset-এর ৪টা noise file-এ input আর split হুবহু এক; শুধু noise আলাদা।
- **নিয়ম:** fit শুধু train-এ, tuning val-এ, report test আর extrap-এ। Test আর extrap কখনো fit-এ যায় না (test দিয়ে প্রমাণ করা)।

## 5. কোন file কী করে

| File | কাজ |
|---|---|
| `evaluation/data_io.py` | Group 1-এর CSV আর `ground_truth.json` পড়ে, column মিলিয়ে দেখে |
| `models/baselines.py` | LR, DT, আর একটা dataset-এ সব model চালানোর `run_dataset` |
| `models/mlp.py` | PyTorch MLP |
| `models/base.py` | common interface (`fit`, `predict`) আর registry |
| `models/gp_plugin_example.py` | Group 3-এর GP জোড়ার template |
| `evaluation/metrics.py` | MAE, MSE, RMSE |
| `evaluation/results_io.py` | `results/results.csv`-তে upsert (duplicate হয় না) |
| `evaluation/summary.py` | mean ± std table আর `FINDINGS.md` |
| `experiments/run_grid.py` | পুরো experiment |
| `experiments/update1.py` | ছোট demo (তোমার laptop-এ ~২ মিনিট) |
| `viz/make_plots.py`, `viz/plots.py` | সব figure আর table |
| `PhysiDiscover_Group2.ipynb` | সব কিছু এক notebook-এ (Colab-এ চলে) |

## 6. তিন model আর বাইরে কেন fail করে

**LR (Linear Regression):** `ŷ = w1·x1 + w2·x2 + … + b` (x = input, w = weight, b = intercept)। সরলরেখা/সমতল বসায়।
- বাইরে: law সরলরেখা হলে (law2) ঠিক থাকে; বাঁকা হলে ফাঁক বাড়তেই থাকে।

**DT (Decision Tree):** "g3 < 0.84?" জাতীয় প্রশ্ন করে data-কে বাক্সে ভাগ করে; prediction = বাক্সের গড়। Depth বাছে val RMSE দেখে।
- বাইরে: শেষ বাক্সের মান-ই থেকে যায়, তাই curve সমান (flat) হয়ে যায়।

**MLP (neural network):** input → 64 → 64 → 1, ReLU; X আর y standardize (scaler শুধু train থেকে); Adam, early stopping (val loss 200 epoch না কমলে থামে)।
- বাইরে: ReLU network সরল টুকরো জোড়া দিয়ে বানানো; data শেষ হলে শেষ টুকরোটা সোজা চলে, বাঁক আর বাড়ে না।

**মূল কথা:** তিনটাই data-র আকার মুখস্থ করে, law শেখে না। GP equation খোঁজে; ঠিক equation পেলে বাইরেও ঠিক থাকবে।

## 7. আমার experiment

- **Block A** (noise আর interp বনাম extrap): ৭ dataset × ৪ noise (0, 1, 5, 10%) × পুরো train × ৫ seed = 140 run।
- **Block B** (sample efficiency): ৭ dataset × n = 25, 50, 100 train row × ৫ seed, noise 5%-এ = 105 run।
- প্রতিটা run-এ প্রতিটা target-এ তিনটা model। মোট 245 run, 7560 row; আমার sandbox-এ 12.8 মিনিট, তোমার laptop-এ আনুমানিক ১.৫ ঘণ্টা। ফল zip-এ আছে, তাই আবার চালানোর দরকার নেই।
- Seed: MLP-র শুরুর weight বদলায়; n ছোট হলে কোন train row নেওয়া হবে সেটাও বদলায়।
- Metric: MAE, MSE, RMSE, সব `*_true`-এর সাথে। আর:

```
error (%) = RMSE ÷ (train split-এ ytrue-এর std) × 100
```

β-র মান ~0.01, কিন্তু 1/α-র ~50; RMSE সরাসরি তুলনা করা যায় না। error (%) scale বাদ দেয়, তাই ১৮টা target পাশাপাশি তুলনা করা যায়।

## 8. Figure কীভাবে পড়বে

রং সব figure-এ এক: নীল = LR, কমলা = DT, সবুজ = MLP; GP এলে dashed রেখা।

**`interp_vs_extrap.png`** — এক ছবিতে পুরো গল্প

![interp vs extrap](../results/figures/dark/interp_vs_extrap.png)

- প্রতিটা সারি একটা target; প্রতিটা panel একটা model।
- হালকা বিন্দু = test error (ভেতরে), গাঢ় বিন্দু = extrap error (বাইরে); মাঝের দাগ = লাফ।
- x-axis log scale: 1 → 10 → 100 মানে প্রতি ধাপে 10 গুণ।
- দেখবে: LR-এর law2 সারিগুলো (সরলরেখা law) বাঁ দিকে, ছোট লাফ; বাকি সব সারিতে বড় লাফ।

**`extrap_slice_*.png`** — একটা input বদলায়, বাকিগুলো training range-এর 75%-এ স্থির

![law2 slice](../results/figures/dark/extrap_slice_law2_trajectory_SM.png)

- মোটা ধূসর = আসল law, ছায়া = training range।
- law2-এ LR আর ধূসর রেখা বাইরেও এক; DT বাইরে সমান হয়ে যায়।

**`rmse_vs_noise_*.png`, `rmse_vs_n_*.png`** — সারি = target, বাঁয়ে test, ডানে extrap

- বিন্দু = ৫ seed-এর গড়, খাড়া দাগ = ± std। y-axis log scale।
- noise plot: বাঁকা law-এ LR-এর লাইন সমান (ভুল আসে তার গঠন থেকে); MLP noise-এর সাথে ওঠে।
- n plot: বাঁ panel-এ data বাড়লে error নামে; ডান panel-এ প্রায় সমান থাকে।

## 9. Table কীভাবে পড়বে

- `results/tables/summary.md`: আগে Headline (noise 5%, পুরো train), তারপর প্রতিটা dataset-এর পুরো table।
- `(3.03 ± 0.22)e-04` মানে 0.000303, seed-ভেদে ± 0.000022।
- **Bold** = ওই group-এ সবচেয়ে কম (সেরা)।
- `extrap / test` = বাইরে error ভেতরের কত গুণ।
- `summary.tex` সরাসরি report-এ বসানো যায় (`booktabs`, `longtable` package লাগে)।

## 10. মূল finding (noise 5%, পুরো train)

1. **ভেতরে MLP সেরা**: ১৮টার ১৩টা target-এ; বাকি ৫টায় LR (সব law2)। Median test error: LR 26%, DT 7%, MLP 3.7%।
2. **বাইরে সবাই খারাপ**: extrap error test-এর গড়ে LR 2.9×, DT 7.8×, MLP 5.8× (৫৪টা জোড়ার ৫৩টায় বাড়ে)।
3. **Model-এর গঠনই আসল**: সরলরেখা law-এ (law2) median extrap error LR 5%, MLP 13%, DT 48%। বাঁকা law-এ LR 93%, DT 85%, MLP 33%।
4. **Noise**: 1% → 10%-এ test error বাড়ে LR 2.0×, DT 3.7×, MLP 4.4×।
5. **বেশি data বাইরের সমস্যা মেটায় না**: n 25 → পুরো train-এ test error কমে MLP 3.0×, কিন্তু extrap কমে মাত্র 2.0× (DT 1.3×, LR 1.4×)।
6. **Seed**: MLP-র ওঠানামা গড়ের ~11%; LR প্রতিটা seed-এ হুবহু এক।

উদাহরণ: law1 SM, β1-এ MLP-র error ভেতরে 3.0%, বাইরে 32% (11 গুণ)। Lotka–Volterra dx/dt-তে 1.3% থেকে 44% (34 গুণ)।

## 11. Group 3-কে কী বলবে

- একই CSV আর একই split ব্যবহার করতে হবে।
- ফল লিখবে `results/results.csv`-তে (`model = GP`; column: `law, target, noise, n, seed, model, split, mae, mse, rmse, recovered`), equation `results/gp_equations.csv`-তে।
- তারপর `python -m viz.make_plots` চালালেই সব table আর figure-এ GP চলে আসবে।
- অথবা `models/gp_plugin_example.py`-এর `gp_search` ভরে `--plugin models.gp_plugin_example --models GP` দিয়ে চালাবে।

## 12. ৭ Dec-এ বলার ৫টা point

1. **কী করেছি**: Group 1-এর ১৮টা target-এ তিনটা baseline, ৪ noise level, ৪ training size, ৫ seed; সব ফল একটা shared CSV-তে।
2. **ভেতরে**: MLP সবচেয়ে ভালো (median error 3.7%), LR সবচেয়ে খারাপ (26%)।
3. **বাইরে**: প্রায় সব জায়গায় error কয়েক গুণ বাড়ে; MLP-এর median error-ও 3.7% থেকে ~30%।
4. **মূল শিক্ষা**: model-এর গঠন law-এর সাথে মিললে (law2-এ LR) বাইরেও ঠিক থাকে; GP ঠিক এই গঠনটাই খোঁজে।
5. **এরপর**: GP-র ফল একই CSV-তে এলে একই table আর figure-এ পাশাপাশি তুলনা।

## 13. সম্ভাব্য প্রশ্ন আর উত্তর

**১. MLP-ই তো ভেতরে সেরা, তাহলে GP কেন?**
বাইরে MLP-র error গড়ে ~6 গুণ বাড়ে, আর MLP কোনো equation দেয় না। GP পড়া যায় এমন equation দেয়; ঠিক হলে বাইরেও ঠিক থাকে।

**২. law2-এ সবচেয়ে সরল model LR কেন সেরা?**
law2 আসলে t-এর সরলরেখা। LR-এর গঠন আর law-এর গঠন এক, তাই বাইরেও ঠিক থাকে। এটাই project-এর hypothesis-এর ছোট প্রমাণ।

**৩. RMSE না দেখিয়ে error (%) কেন?**
β ~0.01 আর 1/α ~50; সরাসরি RMSE তুলনা অর্থহীন। error (%) = RMSE ÷ target-এর std, তাই scale বাদ যায়। আসল RMSE-ও table-এ আছে।

**৪. তুলনা fair কীভাবে?**
সব model একই CSV, একই split, একই metric (`*_true`-এর সাথে) ব্যবহার করে। Tuning শুধু val-এ। প্রতিটা সংখ্যা ৫ seed-এর mean ± std।

**৫. বেশি data দিলে বাইরের error কমে না কেন?**
নতুন data-ও একই range-এর ভেতরে; range-এর বাইরের কোনো তথ্য আসে না। n 25 → পুরো train-এ ভেতরে MLP-র error 3 গুণ কমে, বাইরে মাত্র 2 গুণ।

**৬. Noise বাড়লে LR-এর error কম বাড়ে কেন?**
বাঁকা law-এ LR-এর ভুল আসে তার সরলরেখা-গঠন থেকে (bias), noise থেকে নয়: noise 1% → 10% হলেও error একই থাকে (1.0×)। MLP data-কে কাছ থেকে ধরে, তাই noise-এ বেশি ক্ষতি (4.4×)।

**৭. Law 3-এর two-loop অংশ baseline ধরতে পারে?**
Baseline কোনো আলাদা term দেয় না, শুধু সংখ্যা predict করে। Law 3-এ two-loop অংশের আকার (RMS ~2–5×10⁻⁴) MLP-র নিজের test error-এর (~2–7×10⁻⁴) সমান মাপের, আর 5% noise (~6–14×10⁻⁴) তার চেয়েও বড়। তাই baseline-এর ফলে Law 1 আর Law 3 প্রায় একই দেখায় (MLP-র test error দুটোতেই ~3–4%)। ওই ছোট অংশ আলাদা করে খুঁজে পাওয়া GP-র কঠিন পরীক্ষা।

**৮. তোমার laptop-এ MLP-র সংখ্যা zip-এর সংখ্যা থেকে আলাদা কেন?**
LR আর DT সব computer-এ হুবহু এক সংখ্যা দেয়। MLP-র training লাখো floating-point যোগের উপর চলে; PyTorch version বা CPU বদলালে যোগের ক্রম বদলায়, তাই ফল একটু বদলায়। তোমার laptop-এ (torch 2.14.1) ভেতরে পার্থক্য মাত্র ~0.2%, কিন্তু বাইরে কখনো seed বদলানোর সমান বড়: law2 SM-এর 1/α2-এ 0.053 বনাম 0.118, অথচ ৫টা seed-এই 0.053 থেকে 0.476। এটাও একটা finding: MLP-র extrapolation ভঙ্গুর, ছোট্ট পরিবর্তনেই বাইরের prediction বদলে যায়।

## 14. চালানো আর সাধারণ error

```
pytest -q                                  # 42 passed (LaTeX না থাকলে 41 passed, 1 skipped)
python -m experiments.update1 --style dark # demo: laptop-এ ~২ মিনিট
python -m viz.make_plots --style dark      # সব figure আর table: laptop-এ ~৩ মিনিট
python -m experiments.run_grid --quick     # ঐচ্ছিক retraining: laptop-এ ~১৫ মিনিট
```

Colab-এ: `PhysiDiscover_Group2.ipynb` খুলে প্রথম cell-এ project zip upload, তারপর Run all।

| Error | কারণ | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'models'` | project folder থেকে চালাওনি | `cd PhysiDiscover` করে আবার চালাও |
| `FileNotFoundError: Group 1's data was not found` | `data/` folder নেই (শুধু Group 2-র zip খুলেছ) | combined project zip ব্যবহার করো, অথবা Group 1-এর `data/` এখানে কপি করো |
| `PermissionError: ... results.csv` | file-টা Excel-এ খোলা | Excel বন্ধ করে আবার চালাও |
| torch install-এ `flit_core` বা `inconsistent Name` error | pip পুরনো | `python -m pip install --upgrade pip`, তারপর আবার; অথবা শুধু `pip install -r requirements.txt` (Windows-এ এটাই CPU torch install করে) |
| `Activate.ps1 cannot be loaded` | PowerShell-এর policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, তারপর আবার activate |
