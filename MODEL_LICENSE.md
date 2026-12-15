# Notra Model Weights License (Version 1.0)

This license governs the use, modification, and redistribution of pre-trained Notra model weights, parameters, and checkpoints, in any format or representation ("**Model Weights**"). By downloading, loading, running, or redistributing the Model Weights, you agree to the terms below.

---

## 1. Separation of Code and Model Weights

1. **Inference Software (MIT License):** All source code, exporters, CLI tools, and documentation in this repository are licensed under the **MIT License** (`LICENSE`). You may freely use, modify, and embed the inference code in both open-source and commercial software.
2. **Model Weights (This License):** Any pre-trained Notra model weights, checkpoints, or fine-tuned derivatives distributed by Notra ("**Model Weights**") are **not** licensed under MIT. They are governed by this **Notra Model Weights License** together with any executed **Commercial License Add-on**.

---

## 2. License Tiers

### 2.1 Community, Research & Small-Entity Tier (Free — Under USD $1M Threshold)

Subject to your compliance with Sections 2.3, 3, 4, and 5, Notra grants you a worldwide, non-exclusive, non-transferable, revocable, royalty-free license to download, load, run, fine-tune, and deploy the Model Weights for:

- **Academic & Scientific Research:** Benchmarking, MIR research, scholarly publications, and non-commercial institutional experiments;
- **Personal Music Practice & Study:** Individual musicians, students, and educators transcribing audio for personal learning, rehearsal, ear training, or private study;
- **Non-Commercial Open-Source & Hobbyist Projects:** Projects with no direct or indirect monetization;
- **Indie / Small-Entity Commercial Exemption (Under USD $1,000,000 — Excludes Hosted APIs):** Commercial use—including independent music studios, creators, indie desktop/mobile apps, and DAW plugins—provided that:
  1. **You together with all affiliated, parent, and subsidiary entities** have less than **USD $1,000,000** in trailing 12-month annual gross revenue **and** less than **USD $1,000,000** in cumulative institutional or venture funding raised; **and**
  2. **No Hosted API / MaaS Exclusion:** You do **not** offer the Model Weights (or derivatives thereof) as an external or third-party transcription API, REST/gRPC/WebSocket inference endpoint, or Model-as-a-Service (MaaS).
  *(If you subsequently reach or exceed either USD $1,000,000 threshold, you have a 30-day grace period to transition to a Commercial License under Section 2.2 or cease commercial deployment of the Model Weights.)*
- **Enterprise Evaluation:** Internal, non-production technical evaluation and prototyping for up to 30 days by entities at or above the USD $1,000,000 threshold.

### 2.2 Commercial Add-on License (Required for Hosted APIs or Entities ≥ USD $1M)

You must obtain a separate **Notra Commercial License** before using the Model Weights (or fine-tuned derivatives thereof) in either of the following cases:

1. **Any Hosted API / Model-as-a-Service (Regardless of Revenue or Funding):** Offering, reselling, or operating any public, partner, or third-party audio transcription API, REST/gRPC/WebSocket inference endpoint, or hosted Model-as-a-Service powered by the Model Weights—the USD $1,000,000 small-entity exemption does **not** apply to API/MaaS offerings;
2. **Commercial Use at or above the USD $1,000,000 Threshold:** If you (together with your affiliated, parent, and subsidiary entities) have **USD $1,000,000 or more** in trailing 12-month annual gross revenue **or** cumulative institutional/venture funding raised, any commercial deployment, including:
   - Commercial SaaS, cloud batch-processing pipelines, mobile/desktop apps, or commercial DAW plugins (VST3/AU/AAX) offered for sale, subscription, or ad/freemium monetization;
   - Commercial B2B batch transcription of music catalogs for music publishers, sync agencies, karaoke/backing-track vendors, music education platforms, or media enterprises;
   - Distributing fine-tuned weights, LoRA adapters, or quantized checkpoints derived from Notra Model Weights as part of a commercial offering.

### 2.3 Non-Commercial & Research Redistribution

You may redistribute unmodified Model Weights or derivative weights (including fine-tuned checkpoints, LoRA adapters, and quantized variants) **solely for academic research and non-commercial purposes**, provided that all of the following conditions are satisfied:

1. **Include License:** You distribute a complete, unmodified copy of this `MODEL_LICENSE.md` prominently alongside the weights (and preserve any embedded license metadata where technically supported);
2. **Preserve Source Attribution:** You clearly identify the upstream source—stating that the weights are derived from Notra (e.g., `"Derived from Notra"`), linking to the official Notra repository or model page, and prominently stating any modifications made;
3. **Same License Flow-Down:** Downstream recipients receive the redistributed or derivative weights subject to this same `MODEL_LICENSE.md`, and you do not impose terms that conflict with or purport to waive the commercial licensing requirements in Section 2.2.

---

## 3. Model Output Authorization & Music-Industry Copyright Framework

Music transcription operates on audio recordings that often embody **two separate third-party copyrights**: (a) the **Musical Composition** (melody, harmony, rhythm, arrangement — typically controlled by songwriters and music publishers), and (b) the **Sound Recording / Master** (typically controlled by artists and record labels). Under copyright law in most jurisdictions, a MIDI file or symbolic transcription of a copyrighted song may constitute a reproduction or derivative work of the underlying Musical Composition.

To establish a clear, industry-compliant boundary between **Notra's model rights** and **underlying music copyrights**, the following terms apply:

### 3.1 Input & Output Ownership (Assignment of Notra's Rights in Output)

- **Ownership & Assignment:** You may provide audio files or waveforms as input to the Model Weights ("**Input**") and receive symbolic musical transcriptions or related structured outputs generated by the Model Weights ("**Output**"). As between you and Notra, and to the extent permitted by applicable law, you (a) retain your ownership rights, if any, in Input and (b) own the Output generated from your lawful use of the Model Weights. **We hereby assign to you all our right, title, and interest, if any, in and to Output.**
- **Similarity of Output:** Due to the nature of Automatic Music Transcription, different users processing the same or similar recordings may independently generate identical or substantially similar Outputs. Our assignment above applies solely to your specific Output and does not grant exclusivity over, or restrict others from generating or using, identical or similar Outputs from their own Inputs.
- **Scope of Assignment:** This assignment is subject to your compliance with Section 2 (License Tiers for running the Model Weights) and Section 3.3 (Acceptable Use), and is strictly limited by Section 3.2 (Underlying Music Rights) below.

### 3.2 No Rights Granted in Underlying Musical Works or Recordings (Critical Carve-Out)

- **Zero Third-Party Music Clearance:** Nothing in this License grants you any right, license, permission, or clearance in any third-party Musical Composition (including print, sheet-music, mechanical, synchronization, public performance, or adaptation rights) or any Sound Recording processed as input audio.
- **User Sole Responsibility & Warranty:** You represent and warrant that you own, or have obtained all necessary licenses, consents, or statutory exemptions (such as original authorship, public domain status, publisher/master license, private copying, or fair use / fair dealing under applicable local law) for:
  1. Ingesting and processing the source audio with Notra; and
  2. Storing, sharing, publishing, performing, or commercially exploiting the resulting Outputs.

### 3.3 Music-Industry Acceptable Use

You agree **not** to use the Model Weights or Outputs to:

1. **Unlicensed Commercial Sheet-Music / MIDI Distribution:** Operate a commercial storefront, subscription catalog, or public distribution library selling or monetizing MIDI/transcriptions of copyrighted third-party musical works without appropriate publishing/print/mechanical licenses from the rights holders;
2. **DRM / Rights Circumvention:** Bypass technical protection measures or strip copyright management information from audio or metadata.

---

## 4. Attribution & Provenance Metadata

1. **Attribution:** If you publish research, demos, or products using the Model Weights, please include attribution to Notra (e.g., `"Transcribed with Notra"` and a link to the official repository/model card).
2. **Provenance Notice Preservation:** Default exported outputs may include non-intrusive provenance metadata and an underlying music copyright reminder. Commercial licensees may customize metadata formatting per their Commercial License Add-on, provided no misrepresentation of underlying music copyright clearance is introduced.

---

## 5. Disclaimer of Warranty, Limitation of Liability & Indemnification

- **AS-IS:** The Model Weights are provided `"AS IS"` without warranty of any kind, including accuracy of transcription, fitness for a particular musical or commercial purpose, or non-infringement of third-party musical copyrights.
- **Indemnification:** You agree to defend, indemnify, and hold harmless Notra and its contributors from any third-party claims, damages, royalties, or legal expenses (including copyright infringement claims by music publishers, performing rights organizations, or record labels) arising out of your source audio, your distribution or monetization of Outputs, or your breach of this License.

---

## 6. Commercial Licensing Inquiries

For hosted APIs, commercial deployment above the USD $1,000,000 threshold, DAW plugin embedding, or B2B catalog transcription licenses, please contact the Notra maintainers via the official Notra repository.
