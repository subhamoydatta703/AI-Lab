# Design QA — Heart Risk interface

**final result: passed**

## Reference, implementation, and state

- Source visual truth: [selected first design](ui/design-options/option-1.png).
- Implementation: existing Streamlit application, `app.py`, previewed locally on port 8502. The existing Python runtime, trained models, and inference contract were retained; a separate prototype starter was unnecessary.
- Desktop viewport: **1487 × 1058 CSS pixels**, device scale factor **1**. Source and captured implementation are both **1487 × 1058 pixels**. No resizing or density normalization was needed.
- State compared: initial Assessment, empty measurements, expanded desktop sidebar, no fabricated patient result.
- [Browser-rendered desktop capture](ui/screenshots/assessment-desktop.png).
- [Combined reference/implementation comparison](ui/screenshots/comparison-final.png), source left and implementation right in the same image.
- [Combined focused comparison](ui/screenshots/comparison-detail.png): sidebar, heading, and clinical form typography/spacing at original density.
- [Full-model result](ui/screenshots/assessment-full-result.png), [reduced-model result](ui/screenshots/assessment-reduced-result.png), and [performance view](ui/screenshots/model-performance.png).
- Mobile viewport: **390 × 844 CSS pixels**, device scale factor **1**. [Initial mobile view](ui/screenshots/assessment-mobile.png), [accessible lower form/CTA](ui/screenshots/assessment-mobile-form-bottom.png).
- Machine-readable interaction/console evidence: [browser-verification.json](ui/screenshots/browser-verification.json).

## Intentional changes requested or required

- Recall and accuracy were removed from the Assessment screen at the user's request and moved into Model performance. The result panel contains the individual score, classification, threshold, and SHAP explanation.
- The fasting-glucose label uses **strictly greater than 120 mg/dL**, matching the original UCI feature, rather than the generated image's ≥ symbol.
- ST depression uses the original UCI scale without the mockup's unsupported millimeter label.
- Specialized fields retain original categories and are explicitly optional. No missing measurement becomes a healthy default.
- Native Streamlit input steppers, disclosure panels, keyboard controls, and the sidebar toggle are retained. Native framework chrome and control details are acceptable runtime differences.
- Public dataset examples include direct full/reduced loading buttons inside the disclosure panel, plus the detailed picker. This improves the demo workflow while leaving the initial screen uncluttered.

## Comparison history and fixes

| Review finding | Severity | Fix | Post-fix evidence |
| --- | --- | --- | --- |
| Sidebar header pushed the brand and navigation too far down | P2 | Adjusted header/content spacing while preserving the native sidebar controls | Desktop full-view and focused comparisons |
| Default font did not match the chosen typography; the long navigation label wrapped | P2 | Bundled licensed Inter locally, adjusted navigation spacing and alignment | Focused comparison; Model performance stays on one line |
| Heart icon rendered too small and dark relative to the target | P2 | Used the actual Lucide library asset, adapting dimensions and stroke/color | Desktop comparison; asset attribution retained |
| A mobile sidebar control was overlapped by brand content | P1 | Corrected header/control stacking and retained the visible reopen control | Browser check closes, reopens, and navigates through the mobile sidebar |
| The result-chart legend and long labels competed for the narrow result panel | P2 | Used readable field labels, shortened axis label space, and stacked the legend | Full/reduced result captures; both explanation directions are visible |

The final browser capture and combined comparison were reviewed again after these corrections. No actionable P0/P1/P2 finding remains for the checked states.

## Required fidelity surfaces

**Fonts and typography:** Inter is locally embedded, with a navy display heading, 15px field labels, clearly grouped section headings, and readable supporting text. The source's hierarchy is retained; the explanatory copy is updated for scientific accuracy. Mobile heading and input labels fit without horizontal overflow. Chart tooltips retain the complete measurement label when a long axis label is shortened.

**Spacing and layout rhythm:** The desktop retains the pale sidebar, left grouped form, hairline section dividers, right explanation area, and teal primary action. Form rows align in two columns. At narrow widths they stack into one column. Persistent controls remain reachable; the sidebar can be reopened after collapse.

**Colors and tokens:** Deep teal `#075a60`, navy `#131d2e`, blue-gray supporting text, a pale page/sidebar surface, and understated borders follow the reference direction. Focus treatment and active navigation remain distinguishable. The attribution chart uses labeled rust/teal directions; color alone is not required to identify them.

**Assets and image quality:** The heart/pulse is an attributed Lucide icon with its original library paths, not a handmade drawing or rasterized whole-screen mockup. Material Symbols supply native navigation icons. Inter and both asset licenses are included under `ui/assets/`. The UI remains live editable widgets and real model output. No photographic assets are called for by this visual target.

**Copy and content:** “Project report” is used in navigation. The assessment does not present study recall/accuracy as a person's score. It identifies the binary classification and operating threshold, and distinguishes educational model estimates from diagnosis/future-event risk. Only compatible measured inputs are accepted; labels match the original dataset.

## Interactions verified in the real browser

1. Empty assessment has no evaluation metrics or invented patient score.
2. Submitting missing required measurements shows a validation error.
3. Full-mode public example returns the same score as the saved Python predictor and renders its SHAP chart.
4. Reduced-mode public example returns the same score as its saved Python predictor and renders its SHAP chart.
5. Model performance navigation exposes the actual measured statistics separately.
6. Project report navigation works and its download exactly matches the Markdown report.
7. Mobile sidebar closes, reopens, navigates to performance, and returns to Assessment.
8. The 390px mobile page has **390px document width**, with no horizontal overflow; the form submit action remains accessible by scrolling.
9. Browser page errors and console errors: **none captured**.

The automated Python suite also passed **35 tests** during the UI work. Follow-up checks on the example-loading changes passed all **12 artifact/app integration tests**.

## Implementation checklist

- [x] Match the selected desktop direction with actual functional widgets.
- [x] Keep primary assessment free of study recall and accuracy.
- [x] Preserve both saved predictors and exact-predictor explanations.
- [x] Test navigation, validation, examples, report download, and responsive controls.
- [x] Compare source and rendered result together, including focused typography/form regions.
- [x] Fix identified P1/P2 issues and capture post-fix evidence.
- [x] Retain offline assets and their licenses.

## Follow-up polish

P3 only: native Streamlit steppers, disclosure affordances, and its app menu differ slightly from the generated image. These preserve framework accessibility and do not affect the tested core workflow. Extremely narrow views below 390px, other browsers, and additional assistive-technology combinations were not visually verified in this pass.
