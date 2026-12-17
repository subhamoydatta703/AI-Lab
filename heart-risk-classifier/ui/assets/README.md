# Interface assets

- `heart-pulse.svg`: Lucide `heart-pulse`, downloaded from the official Lucide repository. ISC license retained in `LUCIDE-LICENSE.txt`. Only dimensions, stroke width, and color were adapted for the interface; the original library paths were preserved. Chosen to match the selected heart-and-pulse design.
- `InterVariable.woff2`: Inter variable font, downloaded from the official rsms/inter repository. SIL Open Font License retained in `INTER-LICENSE.txt`. Embedded locally so the interface does not depend on Google Fonts or a network connection at runtime.
- Navigation uses Streamlit's bundled Material Symbols icons.

The design target is `../design-options/option-1.png`, selected by the user. The implemented design intentionally moves recall and accuracy to Model performance, corrects the fasting glucose comparison to strictly greater than 120 mg/dL, and avoids assigning an undocumented millimeter unit to the original UCI `oldpeak` scale.
