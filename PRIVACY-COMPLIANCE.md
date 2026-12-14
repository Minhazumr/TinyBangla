# Privacy Compliance — Tiny Model Learning

Date: 2026-12-14. Not legal advice; confirm with counsel before launch.

## Verdict
Go with: **on-device personal learning by default + opt-in anonymised correction donation**.
Do **not** start with federated learning. It is heavier, updates can leak personal data, and consent/deletion duties remain. Add federated later only with secure aggregation + differential privacy + DPIA.

## Why
- Google Play: disclose collection/use/sharing, valid privacy policy, clear affirmative consent before personal/sensitive data, don't sell, prominent disclosure when use is unexpected. Financial info is sensitive. Data safety form required; collection = transmitting off device. Sources: https://support.google.com/googleplay/android-developer/answer/10144311?hl=en-GB
- Apple: consent even for anonymous collection, easy withdrawal, data minimization, privacy policy in store + app, privacy labels must match actual/SDK collection; disclose third-party AI sharing and get explicit permission. Sources: https://apple-docs.everest.mt/docs/app-store-review/5.1.1/ ; https://flytrap.dev/app-store-guidelines/5-1-1-data-collection
- GDPR: training is processing; need lawful basis (consent cleanest for optional donation), purpose limitation, minimization, retention limits, erasure. Pseudonymised != anonymised. Sources: https://dev.to/custodiaadmin/gdpr-and-ai-training-data-what-you-need-to-know-before-training-on-personal-data-2lha ; https://techietory.com/gdpr-for-data-scientists-responsibilities/
- EU AI Act: narrow transaction classifier is not GPAI/high-risk as described; transparency duties from 2 Aug 2026, tell users AI is used where interaction could mislead; document model/data. Source: https://iapqb.org/research/033-eu-ai-act-timeline-2026.html
- Federated: raw stays local but model updates can leak via inversion/membership inference; combine DP/secure aggregation, DPIA. Sources: https://rtau.blog.gov.uk/2024/11/28/data-protection-considerations-for-implementing-federated-learning-a-regulator-s-perspective/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC13755242/
- Children: Play Families + Apple Kids rules strict; parental gate != parental consent. Exclude children from donation; age gate / adult-only donation. Sources: https://support.google.com/googleplay/android-developer/answer/9893335 ; https://reviewnotes.dev/guides/guideline-1-3-kids-category/
- Cross-border: Bangladesh has no EU adequacy; EU personal data to Bangladesh needs SCCs/TIA or keep EU data in EU / truly anonymise before transfer. Source: https://www.raithub.com/blog/outsourcing-software-development-germany-gdpr

## Recommended design
1. Personal learning ON by default, 100% on-device, reset/export/delete in settings. No server, no identifiers.
2. Donation OFF by default. Separate toggle, plain Bangla/English consent, exact preview of payload before first send.
3. Payload minimization: pattern + corrected canonical category/intent only. Strip names, amounts, account numbers, phone, dates, location, device IDs, IP retention. Reject payloads containing digits/names via on-device filter + server quarantine.
4. Consent: freely given, specific, withdrawable as easily as given; paid/core features never depend on donation.
5. Deletion: delete donated records on request; explain already-trained aggregate model cannot unlearn perfectly, mitigate by training only on aggregated/thresholded patterns (k-anonymity: pattern used only after N independent donations) and periodic retrain from current dataset.
6. No sale, no ads, no tracking, no third-party AI sharing without explicit permission.
7. Store declarations: Play Data Safety + Apple Privacy Labels declare donated user content/financial-adjacent data accurately, encrypted in transit, deletion mechanism, not linked to identity if truly not linked, not used for tracking.
8. Children: donation disabled for under-18 / unknown age where feasible; never target children.
9. Cross-border: host donation endpoint in EU for EU users or use SCCs + transfer assessment; publish sub-processors/regions.
10. Security: TLS, encryption at rest, access control, audit log, retention limit (e.g. raw donations 12 months), DPIA before launch, privacy policy in app + store.
11. Transparency: label AI suggestions, confidence, user confirms sensitive records; model card + dataset summary for open-source release.

## Plain verdict
On-device + opt-in anonymised donation is compliant path for Play, Apple, GDPR if consent/minimization/deletion/labels done right. Federated later, not now.
