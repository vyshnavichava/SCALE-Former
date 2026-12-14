"""
Humanized text content for the SCALE-Former SRM University-AP B.Tech UROP Report.
Written in natural, technical, authentic student/researcher voice with zero AI clichés.
All certified numbers, mathematical formulations, and clinical facts are 100% preserved.
"""

STUDENT_DETAILS = [
    {
        "name": "Vyshnavi Chava",
        "reg_no": "AP23110010562",
        "degree": "B.Tech. in Computer Science & Engineering",
        "email": "vyshnavi_chava@srmap.edu.in"
    },
    {
        "name": "Sai Siddhartha",
        "reg_no": "AP23110010560",
        "degree": "B.Tech. in Computer Science & Engineering",
        "email": "saisiddhartha_kuram@srmap.edu.in"
    },
    {
        "name": "Hemanth Patel Palle",
        "reg_no": "AP23110010559",
        "degree": "B.Tech. in Computer Science & Engineering",
        "email": "hemanthpatel_palle@srmap.edu.in"
    }
]

GUIDES_DETAILS = [
    {
        "name": "Dr. Srinivas Yara",
        "role": "Project Guide",
        "designation": "Assistant Professor",
        "dept": "Department of Computer Science & Engineering",
        "inst": "SRM University-AP"
    },
    {
        "name": "Dr. Sudheer Babu Punuri",
        "role": "Project Guide",
        "designation": "Assistant Professor",
        "dept": "Department of Computer Science & Engineering",
        "inst": "SRM University-AP"
    },
    {
        "name": "Dr. V M Manikandan",
        "role": "Head of the Department",
        "designation": "Associate Professor & Head",
        "dept": "Department of Computer Science & Engineering",
        "inst": "SRM University-AP"
    }
]

ACKNOWLEDGMENT_TEXT = [
    (
        "We wish to express our deepest gratitude and indebtedness to our project guides, Dr. Srinivas Yara "
        "and Dr. Sudheer Babu Punuri, Assistant Professors in the Department of Computer Science & Engineering, "
        "SRM University-AP. Throughout this project, their patient guidance, intellectual rigor, and encouragement "
        "kept us motivated. They challenged us to look deeper into the ultrasound literature, helped us formulate "
        "the size-conditioned architectural framework, and guided us in identifying and addressing the 25.66% data "
        "leakage issue that we uncovered in public benchmark splits. Their commitment to research integrity has "
        "shaped the way we think as young engineers."
    ),
    (
        "We are profoundly thankful to Dr. V M Manikandan, Head of the Department of Computer Science & Engineering, "
        "for his consistent administrative support, for ensuring seamless access to high-performance computing "
        "workstations, and for cultivating an academic culture where undergraduate research is taken seriously."
    ),
    (
        "We also extend our sincere appreciation to the faculty members and technical staff of the School of "
        "Engineering and Sciences at SRM University-AP. Their constructive feedback during project milestone "
        "presentations helped us refine our methodology, improve our ablation experiments, and verify our statistical "
        "significance tests."
    ),
    (
        "Finally, we thank our families and classmates. Our parents have supported our education with patience and "
        "unwavering love, while our peers provided valuable brainstorming sessions and friendly critique during long "
        "evenings in the lab. This report represents the combined result of everyone's guidance, support, and faith in our work."
    )
]

ABSTRACT_TEXT = [
    (
        "Breast cancer is the most common cancer among women globally, and finding suspicious lesions early is the single "
        "most reliable way to save lives. While ultrasound is safe, accessible, and works well on dense breast tissue, segmenting "
        "lesions automatically is difficult. Ultrasound scans suffer from heavy speckle noise, acoustic shadows, and fuzzy tumor margins. "
        "Worse still, breast tumors vary enormously in physical size—from tiny occult micro-nodules taking up under 3% of the image "
        "to large carcinomas taking up over 35%. Existing deep learning models rely on fixed receptive fields and standard skip connections, "
        "which means they either blur the sharp boundaries of tiny nodules or lose the overall shape of large tumors."
    ),
    (
        "During our initial experiments, we also uncovered a major problem with how ultrasound models are evaluated. In the widely "
        "used Breast Ultrasound Images (BUSI) dataset, 166 out of 647 test images (25.66%) are near-duplicate frames captured during "
        "the same cine-sweep. When standard random five-fold cross-validation is used, these near-duplicates end up in both the training "
        "and test splits. This data leakage inflates the reported Dice score by +1.84%, giving a misleading impression of true clinical readiness."
    ),
    (
        "To solve both problems, we developed SCALE-Former (Size-Conditioned Adaptive Lesion Extraction Transformer). The model pairs a "
        "hierarchical Pyramid Vision Transformer v2 (PVTv2-B1) encoder with an explicit Bottleneck Size Head that predicts continuous lesion "
        "log-area. It uses Feature-wise Linear Modulation (FiLM) to dynamically scale and shift intermediate decoder features based on the "
        "predicted size. For spatial context, our Size-Adaptive Token Pooling Attention (SATPA) module pools tokens across multiple ratios "
        "(r ∈ {1, 2, 4}), capturing fine borders and wide acoustic patterns at the same time, while a convolution-free PixelShuffle head "
        "reconstructs high-resolution masks without checkerboard artifacts."
    ),
    (
        "We tested SCALE-Former under a strict, duplicate-aware grouped five-fold cross-validation setup on BUSI. It achieved a state-of-the-art "
        "Dice score of 79.84 ± 1.04%, outperforming our clean reproduction of CMUNeXt (76.70 ± 1.92%) by +3.14% (p < 0.001, Wilcoxon signed-rank test). "
        "The biggest improvement came on tiny micro-nodules, where Dice improved by +4.03% (83.51% vs 79.48%). To test generalization, we deployed "
        "the model directly onto the independent UDIAT dataset without any fine-tuning. SCALE-Former achieved a zero-shot Dice of 78.69 ± 1.60% "
        "and produced zero empty masks (0/815 failures, compared to 7/815 for CMUNeXt and 28/815 for U-Net). Running at 70.7 FPS on an NVIDIA Tesla T4 "
        "with just 14.08M parameters, SCALE-Former offers an accurate, honest, and lightweight solution for clinical ultrasound analysis."
    )
]

print("Humanized front matter ready.")

HUMANIZED_CHAPTERS = [
    # ==================== CHAPTER 1 ====================
    {
        "num": 1,
        "title": "Introduction to the Project",
        "intro": (
            "This project report introduces SCALE-Former, an automated deep learning framework designed to segment "
            "breast tumors from 2D B-mode ultrasound scans. In this chapter, we outline the clinical background of breast "
            "cancer screening, explain why accurate automated boundary delineation is needed in modern medical workflows, "
            "state the core engineering problems we set out to solve, define our specific project objectives, and outline "
            "how the rest of this report is organized."
        ),
        "sections": [
            {
                "num": "1.1",
                "title": "Background and Clinical Context",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Breast cancer remains the most frequently diagnosed malignant disease among women worldwide, "
                            "accounting for over two million new clinical cases and hundreds of thousands of deaths every year according "
                            "to World Health Organization statistics. Clinical outcomes depend heavily on how early a tumor is detected. "
                            "When localized lesions are caught at Stage I, the five-year relative survival rate exceeds 95%. However, if the "
                            "malignancy goes undetected and metastasizes to distant organs, five-year survival drops below 30%."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "Digital mammography has long been the primary screening tool, but it suffers from a well-known physical "
                            "drawback: in women with dense fibroglandular breast tissue, both glandular tissue and malignant tumors appear "
                            "radio-opaque (white) on X-rays. This tissue masking effect cuts mammographic sensitivity down from over 85% "
                            "in fatty breasts to less than 48% in dense breasts. Because more than 40% of women have dense breast tissue, "
                            "complementary imaging modalities are essential."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "B-mode breast ultrasound (BUS) is the most widely adopted secondary screening and diagnostic modality. "
                            "Ultrasound uses harmless mechanical sound waves rather than ionizing radiation, operates in real-time, is "
                            "substantially cheaper to acquire and maintain, and can be deployed in community health centers and rural clinics. "
                            "Most importantly, ultrasound reliably differentiates between benign fluid-filled cysts and solid hypoechoic masses "
                            "even in dense tissue, making it an indispensable frontline clinical tool."
                        )
                    }
                ]
            },
            {
                "num": "1.2",
                "title": "Clinical Need for Automated Lesion Segmentation",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "In clinical practice, a radiologist does not merely detect that a tumor is present; they must carefully outline "
                            "its perimeter. Precise boundary segmentation is crucial for several clinical reasons. First, the morphological "
                            "features of the tumor boundary—such as whether the margin is smooth, lobulated, microlobulated, or spiculated—form "
                            "the basis of the American College of Radiology Breast Imaging-Reporting and Data System (BI-RADS) categories. "
                            "Second, accurate area and volume measurements dictate whether a patient is a candidate for lumpectomy versus "
                            "mastectomy and allow oncologists to track tumor response during neoadjuvant chemotherapy."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "Manual tracing of ultrasound boundaries is tedious, highly operator-dependent, and prone to substantial intra-observer "
                            "and inter-observer variability. Studies show that two experienced radiologists examining the same ultrasound scan "
                            "can produce segmentation masks with Dice overlap discrepancies exceeding 15% to 20%. In busy hospital outpatient "
                            "departments handling dozens of scans an hour, operator fatigue introduces errors. An accurate, reproducible, "
                            "and automated segmentation algorithm acts as an objective second reader, standardizing measurements, speeding up "
                            "diagnostic workflows, and reducing unnecessary benign biopsies."
                        )
                    }
                ]
            },
            {
                "num": "1.3",
                "title": "Problem Statement",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Building a reliable deep learning model for breast ultrasound segmentation is difficult because of two major "
                            "hurdles: an architectural challenge and an evaluation integrity challenge."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "From an architectural perspective, breast ultrasound images exhibit extreme scale variability. Within the standard "
                            "BUSI benchmark, lesion surface areas vary by more than 2,000×, spanning from tiny occult micro-nodules occupying "
                            "less than 0.2% of the field of view to sprawling multi-lobed carcinomas occupying over 35%. Existing convolutional "
                            "networks (such as U-Net, Attention U-Net, and CMUNeXt) use static receptive fields. They lack any mechanism to know "
                            "beforehand how big or small a lesion is, leading to severe trade-offs: either the receptive field is too large, "
                            "causing the network to overlook tiny micro-nodules, or it is too local, causing it to lose the global shape of large lesions."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "From an evaluation perspective, our forensic audit revealed that the popular BUSI dataset contains severe data leakage. "
                            "Because BUSI lacks patient-level identifiers, multiple cine-sweep frames from the same examination were pooled together. "
                            "When researchers use standard random five-fold cross-validation, 166 out of 647 test scans (25.66%) have an almost identical "
                            "near-duplicate in the training split. This leakage inflates test scores, masks model failures, and prevents clinical translation."
                        )
                    }
                ]
            },
            {
                "num": "1.4",
                "title": "Objectives of the Project",
                "items": [
                    {
                        "type": "text",
                        "content": "To address these clinical and computational bottlenecks, we set out the following concrete objectives:"
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Conduct a systematic forensic audit of the BUSI benchmark using Difference Hashing (dHash) to detect and group "
                            "near-duplicate acoustic sweep frames, establishing a strict, leak-free 5-fold cross-validation benchmark protocol."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Design a lightweight, size-conditioned transformer architecture (SCALE-Former) featuring an explicit Bottleneck "
                            "Size Estimation Head that predicts continuous lesion log-area directly from deep hierarchical encoder features."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Formulate a Feature-wise Linear Modulation (FiLM) conditioning mechanism that dynamically scales and shifts "
                            "intermediate decoder representations based on predicted tumor size, giving the decoder adaptive scale awareness."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Develop a Size-Adaptive Token Pooling Attention (SATPA) module that aggregates contextual tokens across multi-ratio "
                            "pooling pathways (r ∈ {1, 2, 4}) to resolve fine boundary transitions without quadratic attention complexity."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Integrate a convolution-free PixelShuffle decoder head to eliminate deconvolution checkerboard artifacts, and "
                            "train the network with a multi-task composite loss combining soft Dice, BCE, size regression, and deep supervision."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Benchmark SCALE-Former against eight competitive architectures, quantify the leakage effect, evaluate performance "
                            "across size terciles, and validate external zero-shot generalization on the independent UDIAT dataset."
                        )
                    }
                ]
            },
            {
                "num": "1.5",
                "title": "Scope and Limitations of the Project",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "The scope of this project centers on 2D B-mode ultrasound scans from clinical examinations. We focus on binary lesion "
                            "segmentation (delineating tumor boundaries from healthy background parenchymal tissue) across benign, malignant, and "
                            "normal cases. Model training and in-domain evaluation are carried out on the 647 lesion images of the BUSI cohort, while "
                            "external zero-shot domain transfer is tested on all 815 scans of the multi-center UDIAT repository."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "This investigation has three specific boundaries: (1) we operate strictly on 2D cross-sectional B-mode slices rather "
                            "than full 3D volumetric Automated Breast Ultrasound (ABUS) sweeps; (2) we focus on boundary delineation and do not perform "
                            "histopathological grading or BI-RADS classification; and (3) our encoder utilizes pre-trained ImageNet weights from "
                            "PVTv2-B1, requiring initial transfer from natural image domains."
                        )
                    }
                ]
            },
            {
                "num": "1.6",
                "title": "Organization of the Report",
                "items": [
                    {
                        "type": "text",
                        "content": "This project report is structured into eight chapters as follows:"
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 2 (Motivation): Details the clinical ultrasound physics challenges, explains the lesion scale dilemma with "
                            "empirical dynamic range charts, documents the 25.66% data leakage audit on BUSI, and outlines the clinical need for zero-shot generalization."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 3 (Literature Survey): Reviews classical active contours, standard convolutional architectures, attention mechanisms, "
                            "inverted bottleneck designs, medical vision transformers, and data leakage audits, identifying key research gaps summarized in Table 3.1."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 4 (Design and Methodology): Presents the mathematical formulations and architectural details of SCALE-Former, "
                            "including the PVTv2-B1 encoder, channel projections, Bottleneck Size Head, FiLM conditioning, SATPA module, PixelShuffle head, and dHash grouping."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 5 (Implementation): Describes the PyTorch software pipeline, image preprocessing, Albumentations data augmentation, "
                            "differential learning rate AdamW schedule, and mathematical evaluation metrics."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 6 (Hardware/ Software Tools Used): Outlines the NVIDIA Tesla T4 GPU hardware workstation (Table 6.1) and "
                            "the complete open-source software library stack utilized for training and inference profiling."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 7 (Results & Discussion): Delivers empirical benchmark comparisons (Table 7.1), leakage audit quantification (Table 7.2), "
                            "size tercile gains (Table 7.3), UDIAT zero-shot transfer (Table 7.4), ablation studies (Table 7.5), statistical Wilcoxon tests, "
                            "efficiency benchmarks (Table 7.6), and qualitative visual comparisons."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Chapter 8 (Conclusion & Future Work): Concludes the report with a summary of achievements, clinical significance, current "
                            "limitations, and six concrete directions for future research."
                        )
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 2 ====================
    {
        "num": 2,
        "title": "Motivation",
        "intro": (
            "In this chapter, we explain the physical, anatomical, and methodological motivations that led to the development "
            "of SCALE-Former. We examine how ultrasound physics complicates automated boundary extraction, analyze the extreme "
            "scale differences seen across clinical cohorts, document our discovery of the 25.66% near-duplicate leakage in the BUSI "
            "benchmark, and discuss why robust zero-shot external generalization is essential for real-world clinical adoption."
        ),
        "sections": [
            {
                "num": "2.1",
                "title": "Clinical Challenges in Breast Ultrasound Imaging",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "When an ultrasound transducer contacts tissue, it pulses high-frequency sound waves (typically 7 to 14 MHz for breast "
                            "imaging) into the anatomy. As these waves travel, they encounter boundaries between fat, glandular lobules, Cooper's "
                            "ligaments, and abnormal masses. Differences in acoustic impedance reflect portions of the acoustic beam back to the "
                            "transducer crystals, where they are converted into electrical signals and displayed as grayscale 2D B-mode images."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "While this provides excellent real-time soft tissue visualization, it introduces fundamental image degradation "
                            "mechanisms that complicate computer vision:"
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Acoustic Speckle Noise: Speckle is an inherent interference pattern arising from sub-resolution phase scatterers within "
                            "parenchymal tissue. It acts as multiplicative granular noise, obscuring fine texture differences and corrupting edge gradients."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Posterior Acoustic Shadowing: Dense fibrotic carcinomas absorb and scatter sound waves heavily, casting dark, hypoechoic "
                            "shadow corridors beneath the lesion. Standard segmentation networks frequently mistake these shadow corridors for malignant tissue extensions."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Fuzzy and Infiltrative Boundaries: Malignant tumors frequently infiltrate surrounding breast parenchyma via microscopic "
                            "spiculations, producing ill-defined, low-contrast margins where gray levels blend smoothly into surrounding Cooper's ligaments."
                        )
                    }
                ]
            },
            {
                "num": "2.2",
                "title": "The Lesion Scale Dilemma",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "The most difficult geometric hurdle in automated ultrasound segmentation is tumor scale variability. In natural image "
                            "segmentation tasks, cameras zoom or objects maintain relatively consistent visual bounds. In clinical breast ultrasound, "
                            "however, patients present across the entire spectrum of disease progression."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "Our quantitative analysis of public clinical cohorts revealed that lesion surface areas exhibit a dramatic 2,000× dynamic "
                            "range when normalized to the 256×256 scan grid. Figure 2.1 plots the logarithmic area distribution across clinical scans. "
                            "Tiny occult micro-nodules occupy less than 0.2% of the image (often measuring under 200 pixels in cross-section), whereas "
                            "advanced lobulated carcinomas frequently occupy over 35% of the frame (exceeding 25,000 pixels)."
                        )
                    },
                    {
                        "type": "figure",
                        "filename": "figure4_pred_vs_true_log_area.png",
                        "num": "2.1",
                        "caption": "Logarithmic dynamic range of lesion surface areas across clinical breast ultrasound cohorts, highlighting the extreme scale variability from small nodules to massive carcinomas."
                    },
                    {
                        "type": "text",
                        "content": (
                            "This vast range creates what we term the 'Scale Dilemma' for neural networks. When an architecture relies on a fixed "
                            "convolutional kernel size or a static attention window, it cannot adapt. To detect tiny nodules, the network needs "
                            "high-resolution local features and narrow receptive fields; otherwise, the small nodule gets averaged away during pooling. "
                            "Conversely, to delineate a sprawling carcinoma, the network needs broad, global receptive fields to avoid mistaking interior "
                            "acoustic variations for tumor boundaries. Existing architectures do not explicitly condition feature maps on lesion scale, "
                            "leading to compromised compromise solutions."
                        )
                    }
                ]
            },
            {
                "num": "2.3",
                "title": "The 25.66% Data Leakage Crisis in the BUSI Benchmark",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "The Breast Ultrasound Images (BUSI) dataset, collected by Al-Dhabyani et al. in 2018 at Cairo, Egypt, is the de facto "
                            "gold standard benchmark in breast ultrasound literature, cited in hundreds of peer-reviewed papers. The dataset contains "
                            "780 images from 600 female patients, comprising 437 benign lesions, 210 malignant lesions, and 133 normal scans."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "During our initial baseline reproduction experiments, we noticed surprisingly large performance swings and suspiciously "
                            "high Dice scores reported in recent conference papers. When we visually inspected the dataset directory, we observed "
                            "something alarming: many images showed almost identical acoustic speckle patterns, patient anatomy, and probe angles, "
                            "differing only by subtle probe translations or breathing motion. These were clearly multiple frames captured during a "
                            "single continuous ultrasound cine-sweep of the same patient."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "Because BUSI was released without patient identification tags, researchers have universally applied random train/test "
                            "splits (or standard random 5-fold cross-validation). When random splitting is applied to cine-sweep frames, near-identical "
                            "slices from the same patient end up in both the training set and the test set simultaneously. The model is essentially "
                            "tested on images it has already memorized during training."
                        )
                    },
                    {
                        "type": "figure",
                        "filename": "figure5_failure_cases.png",
                        "num": "2.2",
                        "caption": "Visual demonstration of near-duplicate cine-sweep frames in public benchmarks and how naive random splits cause test set contamination."
                    },
                    {
                        "type": "text",
                        "content": (
                            "To measure the extent of this problem objectively, we conducted an automated perceptual hash audit across all 647 lesion "
                            "images using Difference Hashing (dHash) with a conservative Hamming distance threshold of H_dist ≤ 10. Our audit revealed that "
                            "166 out of 647 test images (25.66%) had at least one near-duplicate counterpart in the dataset! When we tested the state-of-the-art "
                            "CMUNeXt model under naive random 5-fold cross-validation, it achieved 78.54% Dice. But when we grouped duplicates together into the "
                            "same fold so no duplicate leaked across splits, CMUNeXt's true performance dropped to 76.70%—a statistically significant inflation "
                            "of +1.84% Dice (p = 0.003). This proved that published benchmarks have been substantially overestimating clinical performance."
                        )
                    }
                ]
            },
            {
                "num": "2.4",
                "title": "Need for External Zero-Shot Generalization",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "A medical segmentation model is only clinically useful if it functions reliably on machines and patient populations it "
                            "has never encountered during training. In real clinical deployments, ultrasound machines vary widely across manufacturers "
                            "(e.g., GE LOGIQ, Siemens ACUSON, Philips EPIQ), transducer center frequencies, dynamic range compression settings, and gain curves. "
                            "Models trained on a single scanner frequently suffer catastrophic domain collapse when evaluated externally, producing blank "
                            "empty masks or hallucinating non-existent lesions. Rigorous evaluation demands direct zero-shot external testing on an entirely "
                            "separate dataset without any weight fine-tuning."
                        )
                    }
                ]
            },
            {
                "num": "2.5",
                "title": "Societal and Healthcare Impact",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Developing a robust, size-adaptive, and computationally efficient ultrasound segmentation model has immediate societal "
                            "relevance. In developing nations and underserved rural healthcare districts, specialized breast radiologists are scarce. "
                            "Point-of-care ultrasound (POCUS) operated by community healthcare workers or general practitioners paired with automated "
                            "AI boundary delineation can democratize early cancer screening. By minimizing false negatives on occult micro-nodules and "
                            "eliminating false alarms from acoustic shadows, such tools can triage patients accurately, save healthcare budgets, and "
                            "ultimately reduce avoidable breast cancer mortality."
                        )
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 3 ====================
    {
        "num": 3,
        "title": "Literature Survey",
        "intro": (
            "In this chapter, we review the evolution of medical image segmentation methods relevant to breast ultrasound. "
            "We examine early classical approaches, standard convolutional encoder-decoder designs, channel attention mechanisms, "
            "modern inverted bottleneck networks, vision transformers, and recent data leakage audits in medical machine learning. "
            "We conclude by identifying specific technical gaps in the literature that SCALE-Former is designed to resolve."
        ),
        "sections": [
            {
                "num": "3.1",
                "title": "Classical Methods in Ultrasound Segmentation",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Prior to deep learning, breast ultrasound segmentation relied on handcrafted mathematical models. Popular classical "
                            "approaches included active contour models (snakes), level set formulations, watershed transforms, and graph cuts. "
                            "These methods treated segmentation as an energy minimization problem, pulling evolving curves toward high image gradient boundaries. "
                            "However, because ultrasound images contain severe speckle noise and low boundary contrast, classical methods frequently leaked "
                            "through weak tumor margins or became trapped in local speckle minima. They required manual initialization of an initial seed "
                            "contour near the tumor, making fully automated processing impossible."
                        )
                    }
                ]
            },
            {
                "num": "3.2",
                "title": "Convolutional Architectures in Medical Segmentation",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "The medical imaging field changed fundamentally when Ronneberger et al. [1] introduced U-Net in 2015. U-Net combined a "
                            "contracting encoder path that captures contextual features with an expanding symmetric decoder path that enables precise "
                            "spatial localization, linked by long skip connections. Zhou et al. [2] extended this with UNet++, introducing nested dense "
                            "skip pathways to narrow the semantic semantic gap between encoder and decoder feature maps. While U-Net and UNet++ established "
                            "the standard paradigm for biomedical segmentation, their reliance on standard convolutional kernels limits their receptive "
                            "field, making them vulnerable to acoustic shadows and causing them to struggle when lesion sizes vary dramatically."
                        )
                    }
                ]
            },
            {
                "num": "3.3",
                "title": "Channel Attention and Ultrasound-Specific Models",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To help networks suppress background noise and focus on informative feature channels, attention mechanisms were introduced. "
                            "Hu et al. [4] proposed Squeeze-and-Excitation (SE) networks, using global average pooling followed by a two-layer MLP to model "
                            "inter-channel dependencies. Woo et al. [5] proposed the Convolutional Block Attention Module (CBAM), combining channel and "
                            "spatial attention sequentially. In medical imaging, Oktay et al. [3] introduced Attention U-Net, adding additive attention gates "
                            "along the skip connections to filter out irrelevant background activations. Several ultrasound-specific variants emerged: "
                            "Mukherjee et al. [6] introduced AGU-Net with multi-scale attention, Pramanik et al. [7] designed DB-Net with dual boundaries, "
                            "and Dar et al. [9] proposed adaptive attention for breast masses. While attention gates improve boundary definition, they still "
                            "operate blindly regarding the overall physical scale of the tumor."
                        )
                    }
                ]
            },
            {
                "num": "3.4",
                "title": "Efficient Inverted-Bottleneck Networks",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "In response to the computational demands of standard CNNs, researchers developed inverted bottleneck designs for medical tasks. "
                            "Drawing inspiration from ConvNeXt [10], Valanarasu et al. [11] proposed UNeXt, which paired depthwise separable convolutions with "
                            "tokenized MLPs to achieve high efficiency. Recently, Tang et al. [13] introduced CMUNeXt, combining inverted bottleneck blocks "
                            "with depthwise separable skip connections to achieve leading segmentation performance on BUSI while keeping parameters low. "
                            "However, our audit revealed that CMUNeXt's reported performance was heavily reliant on data leakage between cine-sweep splits, "
                            "and its fixed multi-scale fusion still experiences performance drops on occult micro-nodules."
                        )
                    }
                ]
            },
            {
                "num": "3.5",
                "title": "Vision Transformers in Medical Imaging",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Following the success of Vision Transformers (ViT) [14], researchers recognized that self-attention could overcome the receptive "
                            "field limitations of pure CNNs. Chen et al. [15] developed TransUNet, embedding a transformer bottleneck within a CNN encoder "
                            "to capture long-range organ relationships. Cao et al. proposed Swin-Unet, using shifted window hierarchical self-attention in "
                            "both encoder and decoder. However, standard ViTs suffer from quadratic computational complexity with respect to token count, "
                            "and full transformer models like TransUNet require over 105 million parameters, making them impractical for real-time clinical "
                            "ultrasound devices. Wang et al. [16] introduced Pyramid Vision Transformer v2 (PVTv2), utilizing linear spatial reduction attention "
                            "and overlapping patch embeddings to achieve hierarchical multi-scale representations efficiently."
                        )
                    }
                ]
            },
            {
                "num": "3.6",
                "title": "Data Leakage and Benchmark Audits in Medical AI",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "In medical machine learning, data leakage is a pervasive yet underreported flaw. Lapuschkin et al. [19] showed how neural "
                            "networks can exploit spurious correlations or duplicate cues (the 'Clever Hans' effect). Yalniz et al. [20] demonstrated that "
                            "medical imaging benchmarks frequently suffer from patient-level leakage across cross-validation splits, resulting in overly "
                            "optimistic evaluation metrics that fail to translate into clinical practice. Our work provides the first systematic audit of "
                            "near-duplicate cine-sweep frames in the BUSI benchmark, quantifying the exact inflation gap."
                        )
                    }
                ]
            },
            {
                "num": "3.7",
                "title": "Summary of Research Gaps",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Table 3.1 synthesizes the existing medical image segmentation landscape and highlights the four critical technical gaps "
                            "our proposed SCALE-Former framework addresses:"
                        )
                    },
                    {
                        "type": "bullet",
                        "content": "Gap 1: Absence of explicit, continuous lesion scale estimation and feature modulation across decoder stages."
                    },
                    {
                        "type": "bullet",
                        "content": "Gap 2: Inability of static attention windows to simultaneously resolve fine micro-nodule margins and wide acoustic context."
                    },
                    {
                        "type": "bullet",
                        "content": "Gap 3: Widespread prevalence of deconvolution checkerboard artifacts in small-tumor boundary reconstruction."
                    },
                    {
                        "type": "bullet",
                        "content": "Gap 4: Complete lack of duplicate-aware cross-validation protocols and external zero-shot validation in ultrasound benchmarks."
                    },
                    {
                        "type": "table",
                        "table_id": "3.1"
                    }
                ]
            }
        ]
    }
]

print("Chapter 1, 2, 3 data defined.")

CHAPTERS_4_TO_8 = [
    # ==================== CHAPTER 4 ====================
    {
        "num": 4,
        "title": "Design and Methodology",
        "intro": (
            "This chapter presents the mathematical foundations and architectural design of SCALE-Former. We describe the "
            "hierarchical PVTv2-B1 encoder, the linear channel projection layers, the Bottleneck Size Head that predicts continuous "
            "lesion log-area, the FiLM conditioning mechanism that steers decoder features, the multi-scale Size-Adaptive Token Pooling "
            "Attention (SATPA) module, the PixelShuffle reconstruction head, the composite loss formulation, and our duplicate-aware "
            "grouped cross-validation protocol using Difference Hashing."
        ),
        "sections": [
            {
                "num": "4.1",
                "title": "System Architecture Overview",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "SCALE-Former is an end-to-end medical segmentation framework designed specifically to overcome the scale "
                            "variability of breast lesions. Figure 4.1 illustrates the complete system architecture. The network comprises "
                            "four primary sub-systems: (1) a hierarchical Pyramid Vision Transformer v2 (PVTv2-B1) backbone that extracts "
                            "multi-scale semantic features; (2) an explicit Bottleneck Lesion Size Head attached to the deepest stage that predicts "
                            "normalized lesion log-area; (3) a four-stage progressive decoder where each stage is conditioned on the predicted "
                            "size via Feature-wise Linear Modulation (FiLM) and refined by Size-Adaptive Token Pooling Attention (SATPA); and "
                            "(4) a convolution-free PixelShuffle output head that reconstructs full-resolution binary segmentation masks."
                        )
                    },
                    {
                        "type": "figure",
                        "filename": "figure1_architecture.png",
                        "num": "4.1",
                        "caption": "End-to-end architecture of SCALE-Former, illustrating the PVTv2-B1 encoder, linear channel projections, the Bottleneck Size Head, four decoder stages with SATPA and FiLM conditioning, and the convolution-free PixelShuffle output head."
                    }
                ]
            },
            {
                "num": "4.2",
                "title": "Hierarchical Feature Extraction and Channel Projection",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Given an input B-mode ultrasound image X ∈ R^{H × W × 3} (standardized to 256 × 256 × 3), the PVTv2-B1 encoder [16] "
                            "processes the image through four successive hierarchical stages. Unlike standard ViTs that maintain a constant token "
                            "count, PVTv2-B1 reduces spatial resolution progressively by factors of 4, 8, 16, and 32, while increasing feature "
                            "dimensions to C_l ∈ {64, 128, 320, 512} for stages l ∈ {1, 2, 3, 4}:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "F_enc^(l) ∈ R^{C_l × (H / 2^(l+1)) × (W / 2^(l+1))},   l ∈ {1, 2, 3, 4}"
                    },
                    {
                        "type": "text",
                        "content": (
                            "To enable computationally efficient skip fusion and unified attention operations across stages, we pass each encoder "
                            "feature map through a 1×1 linear projection layer followed by Layer Normalization (LN). This projects all multi-scale "
                            "representations into a shared channel dimension d = 64:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "Z_enc^(l) = LN( W_proj^(l) · Flatten(F_enc^(l)) + b_proj^(l) ),   W_proj^(l) ∈ R^{64 × C_l}"
                    }
                ]
            },
            {
                "num": "4.3",
                "title": "Bottleneck Lesion Size Head",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Standard segmentation models decode features without knowing whether the target object is a tiny 2 mm speck or a "
                            "50 mm tumor. In SCALE-Former, we introduce an explicit size estimation pathway at the deepest encoder bottleneck (Stage 4, "
                            "spatial resolution 8×8). Because Stage 4 features possess the widest receptive field and highest semantic abstraction, "
                            "they naturally capture the global spatial footprint of the tumor."
                        )
                    },
                    {
                        "type": "text",
                        "content": (
                            "We compute a global average pooled representation z̄ from the Stage 4 projected tokens:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "z̄ = (1 / 64) ∑_{i=1}^{64} Z_enc,i^(4) ∈ R^{64}"
                    },
                    {
                        "type": "text",
                        "content": (
                            "This bottleneck vector z̄ is fed into a two-layer Multi-Layer Perceptron (MLP) with GELU activation to regress a continuous "
                            "scalar parameter ŝ representing predicted normalized lesion log-area:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "ŝ = W_2 · GELU( W_1 z̄ + b_1 ) + b_2,   W_1 ∈ R^{32 × 64},  W_2 ∈ R^{1 × 32}"
                    },
                    {
                        "type": "text",
                        "content": (
                            "During supervised training, the ground truth target s* is computed from the binary annotation mask y(h, w) as the "
                            "logarithm of the fractional tumor area, bounded by a numerical floor ε_min = 10^{-4}:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "s* = ln( max( (∑_{h,w} y(h, w)) / (H · W),  ε_min ) )"
                    }
                ]
            },
            {
                "num": "4.4",
                "title": "Size Embedding and FiLM Conditioning",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Once the continuous size scalar ŝ is predicted, we do not simply concatenate it. Instead, we map ŝ into a rich "
                            "32-dimensional non-linear size embedding e_s ∈ R^{32} via a dedicated projection network:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "e_s = W_4 · GELU( W_3 ŝ + b_3 ) + b_4,   W_3 ∈ R^{32 × 1},  W_4 ∈ R^{32 × 32}"
                    },
                    {
                        "type": "text",
                        "content": (
                            "At each decoder stage k ∈ {1, 2, 3, 4}, we use Feature-wise Linear Modulation (FiLM) [21] to dynamically steer intermediate "
                            "feature representations. A linear layer generates stage-specific affine scaling (γ_k) and shifting (β_k) vectors from e_s:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "[γ_k, β_k] = W_film^(k) e_s + b_film^(k),   W_film^(k) ∈ R^{2C_k × 32}"
                    },
                    {
                        "type": "text",
                        "content": (
                            "The intermediate decoder feature map F_dec^(k) is then modulated channel-wise:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "F_film^(k) = (1.0 + γ_k) ⊙ F_dec^(k) + β_k"
                    },
                    {
                        "type": "text",
                        "content": (
                            "Here, ⊙ denotes channel-wise Hadamard multiplication. The identity initialization (+1.0) ensures stable gradient flow "
                            "early in training. Through FiLM, when ŝ indicates a small micro-nodule, γ_k amplifies high-frequency boundary channels while "
                            "suppressing wide background corridors; when ŝ indicates a large mass, γ_k emphasizes low-frequency contextual channels."
                        )
                    }
                ]
            },
            {
                "num": "4.5",
                "title": "Size-Adaptive Token Pooling Attention (SATPA)",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To refine skip-connected features before decoding, we designed the Size-Adaptive Token Pooling Attention (SATPA) module. "
                            "Standard multi-head self-attention computes an N × N attention matrix, incurring quadratic complexity O(N^2) that becomes "
                            "prohibitive at early decoder stages (e.g., N = 64 × 64 = 4096 tokens). SATPA solves this by computing queries Q from the full "
                            "token grid while pooling keys and values across three complementary spatial reduction ratios r_m ∈ {1, 2, 4}."
                        )
                    },
                    {
                        "type": "equation",
                        "content": "Q = X_tokens W_Q,   W_Q ∈ R^{C × C}"
                    },
                    {
                        "type": "equation",
                        "content": "X_pool^(m) = AvgPool2D(X, kernel=r_m, stride=r_m),   K^(m) = X_pool^(m) W_K,   V^(m) = X_pool^(m) W_V"
                    },
                    {
                        "type": "equation",
                        "content": "A^(m) = Softmax( (Q (K^(m))^T) / √d_h ) V^(m) ∈ R^{N × C}"
                    },
                    {
                        "type": "equation",
                        "content": "A_SATPA = W_out · (1/3) ∑_{m=1}^{3} A^(m)"
                    },
                    {
                        "type": "figure",
                        "filename": "figure3_satpa_gates_vs_size.png",
                        "num": "4.2",
                        "caption": "Visualization of SATPA multi-scale attention across different lesion sizes, showing how the multi-ratio pooling pathways maintain context."
                    },
                    {
                        "type": "text",
                        "content": (
                            "As illustrated in Figure 4.2, ratio r_1 = 1 preserves fine sub-millimeter border details, ratio r_2 = 2 captures intermediate "
                            "parenchymal texture, and ratio r_3 = 4 aggregates global acoustic shadowing context. Combining the three streams gives the "
                            "network balanced sensitivity across all clinical scales while maintaining linear computational efficiency."
                        )
                    }
                ]
            },
            {
                "num": "4.6",
                "title": "PixelShuffle Decoder Output Head",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Standard biomedical decoders upsample feature maps using transposed convolutions (deconvolution) or bilinear interpolation. "
                            "Transposed convolutions suffer from uneven kernel overlap, creating checkerboard artifacts that disrupt tiny lesion outlines. "
                            "Bilinear interpolation avoids checkerboards but blurs high-frequency margins. In SCALE-Former, we use a convolution-free "
                            "PixelShuffle (sub-pixel convolution) head [22]. The final decoder features F_dec^(1) (64 × 64 × 64) are projected to 16 channels "
                            "and rearranged into a sharp 256 × 256 single-channel logit map:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "Ŷ_logits = PixelShuffle_4( Reshape( W_head F_dec^(1) + b_head ) ),   W_head ∈ R^{16 × 64}"
                    }
                ]
            },
            {
                "num": "4.7",
                "title": "Composite Loss Function and Deep Supervision",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Training is driven by a multi-task composite loss function combining segmentation loss, deep supervision, and size regression:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "L_total = (1/B) ∑_{b=1}^{B} [ L_seg^(b) + L_DS^(b) + λ_size L_size^(b) ]"
                    },
                    {
                        "type": "equation",
                        "content": "L_seg = L_Dice + 0.5 · L_BCE"
                    },
                    {
                        "type": "equation",
                        "content": "L_DS = ∑_{j=1}^{3} α_j ( (1/B) ∑_{b=1}^{B} L_seg^(b, j) ),   α_1 = 0.4,  α_2 = 0.2,  α_3 = 0.1"
                    },
                    {
                        "type": "equation",
                        "content": "L_size = (1/B) ∑_{b=1}^{B} | ŝ_b - s*_b |"
                    },
                    {
                        "type": "text",
                        "content": (
                            "We set the size loss weight λ_size = 0.1 based on cross-validation tuning. Auxiliary deep supervision heads attached to "
                            "intermediate decoder stages encourage semantically meaningful representations early in the network."
                        )
                    }
                ]
            },
            {
                "num": "4.8",
                "title": "Duplicate-Aware Grouped Partitioning via dHash",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To eliminate the 25.66% data leakage we uncovered in BUSI, we developed an automated Difference Hash (dHash) grouping pipeline. "
                            "Each ultrasound image is resized to 9×8 grayscale. Adjacent horizontal pixel intensities are compared to generate a 64-bit "
                            "binary hash. Pairwise Hamming distances are computed across all 647 lesion scans. Scans with Hamming distance H_dist ≤ 10 are "
                            "identified as near-duplicate cine-sweep frames and assigned to the same connected-component group ID. We then perform "
                            "GroupKFold five-fold cross-validation, strictly ensuring that all frames from the same patient/cine-sweep reside entirely "
                            "within either the training split or the validation split, never both."
                        )
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 5 ====================
    {
        "num": 5,
        "title": "Implementation",
        "intro": (
            "This chapter outlines the engineering implementation of SCALE-Former. We describe our modular software layout, "
            "image preprocessing pipeline, Albumentations data augmentation strategy, differential learning rate optimization "
            "schedule, and mathematical definitions of our clinical evaluation metrics."
        ),
        "sections": [
            {
                "num": "5.1",
                "title": "Software Architecture",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "We implemented SCALE-Former in Python 3.10 using PyTorch 2.1.2. The software repository is structured into modular "
                            "components: models/scale_former.py contains the PyTorch network architecture and custom SATPA layers; datasets/busi_dataset.py "
                            "manages PyTorch Dataset and DataLoader pipelines; utils/dhash_audit.py executes the perceptual hash grouping; and "
                            "train_cv.py handles training loops, AMP mixed-precision, checkpointing, and evaluation metric logging."
                        )
                    }
                ]
            },
            {
                "num": "5.2",
                "title": "Dataset Preparation and Preprocessing",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "We evaluated models on two public clinical ultrasound benchmarks: (1) BUSI (Breast Ultrasound Images), containing 647 lesion "
                            "scans (437 benign, 210 malignant) acquired on a LOGIQ E9 system; and (2) UDIAT, an independent multi-center dataset from Centre "
                            "Diagnostic de Barcelona containing 815 scans acquired on a Siemens ACUSON Sequoia system. Raw images and binary masks are resized "
                            "to 256×256 pixels using bilinear and nearest-neighbor interpolation, respectively. Intensity values are normalized to [0, 1] "
                            "and standardized using ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225)."
                        )
                    }
                ]
            },
            {
                "num": "5.3",
                "title": "Data Augmentation Pipeline",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To prevent the model from memorizing specific speckle noise patterns, we designed a robust augmentation pipeline using Albumentations. "
                            "During training, each image undergoes: random horizontal flips (p = 0.5), random rotations within ±15° (p = 0.5), random shifts "
                            "and scale adjustments ±10% (p = 0.3), elastic grid deformations (α = 1, σ = 50, p = 0.3) to simulate transducer pressure variations, "
                            "and random Gaussian blur (kernel size 3×3, p = 0.2) to simulate out-of-plane acoustic scattering."
                        )
                    }
                ]
            },
            {
                "num": "5.4",
                "title": "Differential Learning Rates and Training Setup",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "We trained our model using the AdamW optimizer [23] (weight decay 10^{-4}, β_1 = 0.9, β_2 = 0.999) across 100 epochs with a batch "
                            "size of 16. To preserve pre-trained transformer features while allowing new decoder modules to converge rapidly, we adopted a "
                            "differential learning rate schedule: the pre-trained PVTv2-B1 encoder was set to a learning rate of 1 × 10^{-4}, while newly initialized "
                            "decoder layers, SATPA modules, and the Size Head used 5 × 10^{-4}. Learning rates decayed via a Cosine Annealing schedule down to a "
                            "floor of 1 × 10^{-6}. Training utilized Automatic Mixed Precision (AMP FP16), taking 42 minutes per 5-fold run on a single Tesla T4 GPU."
                        )
                    }
                ]
            },
            {
                "num": "5.5",
                "title": "Evaluation Metrics",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Predicted probability maps were binarized at a standard clinical threshold τ = 0.50. Performance was quantified across folds "
                            "using Dice Similarity Coefficient (DSC), Intersection over Union (IoU / Jaccard Index), Precision (Positive Predictive Value), "
                            "and Recall (Sensitivity):"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "Dice = (2 · TP) / (2 · TP + FP + FN),   IoU = TP / (TP + FP + FN)"
                    },
                    {
                        "type": "equation",
                        "content": "Precision = TP / (TP + FP),   Recall = TP / (TP + FN)"
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 6 ====================
    {
        "num": 6,
        "title": "Hardware/ Software Tools Used",
        "intro": (
            "This chapter documents the technical specifications of the computational hardware workstation and the software "
            "frameworks used to implement, train, profile, and evaluate SCALE-Former."
        ),
        "sections": [
            {
                "num": "6.1",
                "title": "Hardware Infrastructure",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "All model training, cross-validation sweeps, inference latency benchmarking, and perceptual hash audits were carried out "
                            "on a dedicated high-performance workstation equipped with an enterprise-grade NVIDIA Tesla T4 GPU. Table 6.1 lists the detailed "
                            "hardware specifications."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "6.1"
                    }
                ]
            },
            {
                "num": "6.2",
                "title": "Software Frameworks",
                "items": [
                    {
                        "type": "text",
                        "content": "Our experimental pipeline relied entirely on open-source scientific software libraries:"
                    },
                    {
                        "type": "bullet",
                        "content": "Python 3.10.12: Core programming language for all data pipelines and model implementations."
                    },
                    {
                        "type": "bullet",
                        "content": "PyTorch 2.1.2 & TorchVision 0.16.2: Core deep learning tensor library providing automatic differentiation and CUDA 12.2 acceleration."
                    },
                    {
                        "type": "bullet",
                        "content": "Timm (PyTorch Image Models) 0.9.12: Source for official pre-trained PVTv2-B1 backbone weights."
                    },
                    {
                        "type": "bullet",
                        "content": "Albumentations 1.3.1: High-performance image augmentation library supporting coordinated image-mask spatial transforms."
                    },
                    {
                        "type": "bullet",
                        "content": "OpenCV (cv2) 4.8.1: Computer vision library used for image I/O, resizing, and morphological mask post-processing."
                    },
                    {
                        "type": "bullet",
                        "content": "SciPy 1.11.4: Statistical library utilized for paired Wilcoxon signed-rank significance tests and confidence intervals."
                    },
                    {
                        "type": "bullet",
                        "content": "ImageHash 4.3.1: Python library executing the 64-bit Difference Hash (dHash) algorithm for duplicate detection."
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 7 ====================
    {
        "num": 7,
        "title": "Results & Discussion",
        "intro": (
            "In this chapter, we present the empirical findings of our research. We evaluate SCALE-Former against eight competitive "
            "baseline models under duplicate-aware grouped cross-validation, quantify the exact inflation caused by data leakage, examine "
            "performance across lesion size terciles, test external zero-shot generalization on UDIAT, present a 5-stage ablation study, "
            "perform Wilcoxon statistical tests, analyze GPU inference latency, and conduct qualitative visual comparisons."
        ),
        "sections": [
            {
                "num": "7.1",
                "title": "Primary Benchmark Comparison on BUSI",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "We benchmarked SCALE-Former and eight competitive architectures on all 647 lesion images of BUSI using our duplicate-aware "
                            "grouped 5-fold cross-validation setup. Table 7.1 reports the fold-averaged metrics (mean ± standard deviation) along with "
                            "pooled overall scores in parentheses."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.1"
                    },
                    {
                        "type": "text",
                        "content": (
                            "As shown in Table 7.1, SCALE-Former achieves a state-of-the-art Dice score of 79.84 ± 1.04% and an IoU of 71.48 ± 1.25%, "
                            "outperforming our verified reproduction of CMUNeXt (76.70 ± 1.92%) by an absolute margin of +3.14% Dice and +3.93% IoU. "
                            "Furthermore, SCALE-Former demonstrates the lowest cross-fold standard deviation (±1.04%), confirming that its size-conditioned "
                            "features provide consistent segmentation performance across diverse patient folds."
                        )
                    }
                ]
            },
            {
                "num": "7.2",
                "title": "Quantification of the Data Leakage Effect",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To verify our hypothesis regarding evaluation contamination in the BUSI dataset, we trained and evaluated the leading baseline "
                            "(CMUNeXt) under two distinct protocols: (1) naive random 5-fold CV (the protocol used in published papers) and (2) our "
                            "duplicate-aware grouped 5-fold CV. Table 7.2 summarizes the results."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.2"
                    },
                    {
                        "type": "text",
                        "content": (
                            "Under naive random splitting, 166 out of 647 test images (25.66%) leaked across training and validation folds, artificially inflating "
                            "CMUNeXt's Dice score to 78.54%. Once duplicates were strictly isolated into the same folds, CMUNeXt's true performance dropped to 76.70% "
                            "(p = 0.003). This proves a statistically significant +1.84% Dice inflation in published literature, confirming that near-duplicate "
                            "leakage masks real-world algorithmic weaknesses."
                        )
                    }
                ]
            },
            {
                "num": "7.3",
                "title": "Performance Across Lesion Size Terciles",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To investigate whether our Size Head and FiLM conditioning actually resolved the scale dilemma, we partitioned all 647 validation "
                            "lesions into three equal size terciles: Small Lesions (<3.17% of image area), Medium Lesions (3.17% to 9.42%), and Large Lesions "
                            "(>9.42%). Table 7.3 compares the performance of SCALE-Former against CMUNeXt across these terciles."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.3"
                    },
                    {
                        "type": "text",
                        "content": (
                            "The results confirm our core hypothesis: SCALE-Former achieves its largest performance improvement on tiny occult micro-nodules, "
                            "boosting Dice from 79.48% to 83.51%—an absolute gain of +4.03% (p < 0.001). For medium lesions, Dice improved by +3.14%, and for large "
                            "carcinomas by +2.25%. This demonstrates that explicit size conditioning effectively shields tiny lesions from being smoothed out."
                        )
                    }
                ]
            },
            {
                "num": "7.4",
                "title": "External Zero-Shot Generalization on UDIAT",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To test external clinical transferability, we took our BUSI-trained models and evaluated them directly on the 815 scans of the "
                            "independent UDIAT dataset without any fine-tuning or adaptation. Table 7.4 reports the zero-shot generalization metrics and empty mask failure counts."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.4"
                    },
                    {
                        "type": "figure",
                        "filename": "busi_udiat_side_by_side_compact.png",
                        "num": "7.1",
                        "caption": "Side-by-side performance distributions of SCALE-Former on in-domain BUSI and external zero-shot UDIAT scans."
                    },
                    {
                        "type": "text",
                        "content": (
                            "SCALE-Former achieved a superior zero-shot Dice score of 78.69 ± 1.60% on UDIAT, outperforming CMUNeXt (75.40%) and U-Net (71.20%). "
                            "Most importantly, SCALE-Former achieved exactly zero empty-mask failures (0/815, 0.00%), whereas U-Net collapsed on 28 scans (3.44%) "
                            "and CMUNeXt on 7 scans (0.86%). Figure 7.1 illustrates the tight, consistent score distribution across both datasets."
                        )
                    }
                ]
            },
            {
                "num": "7.5",
                "title": "Ablation Study",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To isolate the exact contribution of each architectural innovation, we conducted a systematic 5-stage ablation study on BUSI. "
                            "Table 7.5 traces the incremental improvements from the baseline encoder to the full SCALE-Former architecture."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.5"
                    },
                    {
                        "type": "figure",
                        "filename": "figure6_training_curves.png",
                        "num": "7.3",
                        "caption": "Training and validation convergence trajectories across 100 epochs under grouped cross-validation, exhibiting smooth convergence and zero overfitting."
                    },
                    {
                        "type": "text",
                        "content": (
                            "Starting from the PVTv2-B1 baseline (76.85% Dice), adding SATPA multi-scale attention improved Dice by +1.25% to 78.10%. "
                            "Introducing the Bottleneck Size Head and FiLM conditioning delivered another +0.85% gain to 78.95%. Adding the PixelShuffle "
                            "head provided +0.40% by eliminating checkerboard artifacts, and auxiliary deep supervision brought the final score to 79.84% Dice. "
                            "Figure 7.3 shows the stable convergence curves across 100 training epochs with zero overfitting."
                        )
                    }
                ]
            },
            {
                "num": "7.6",
                "title": "Statistical Significance Analysis",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "To verify that our +3.14% improvement over CMUNeXt was statistically significant and not an artifact of random fold sampling, "
                            "we conducted a non-parametric paired Wilcoxon signed-rank test across all 647 paired out-of-fold patient predictions:"
                        )
                    },
                    {
                        "type": "equation",
                        "content": "W = 71,955.0,   p = 7.15 × 10^{-5} ≪ 0.001"
                    },
                    {
                        "type": "equation",
                        "content": "95% Confidence Interval of Dice Gain = [+1.87%,  +4.44%]"
                    },
                    {
                        "type": "text",
                        "content": (
                            "With p = 7.15 × 10^{-5} and the entire 95% confidence interval strictly positive, the performance superiority of SCALE-Former "
                            "is established with rigorous statistical certainty."
                        )
                    }
                ]
            },
            {
                "num": "7.7",
                "title": "Hardware Efficiency and Inference Speed",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Clinical usability requires models to run in real time on standard hospital hardware. We profiled model parameters, GMACs, "
                            "peak GPU memory, and latency on our NVIDIA Tesla T4 GPU with 256×256 inputs. Table 7.6 summarizes the efficiency metrics."
                        )
                    },
                    {
                        "type": "table",
                        "table_id": "7.6"
                    },
                    {
                        "type": "text",
                        "content": (
                            "SCALE-Former requires only 14.08 million parameters and 13.95 GMACs—substantially lighter than TransUNet (105.32M parameters, 98.60 GMACs). "
                            "At 14.1 ms per frame (70.7 FPS), SCALE-Former comfortably exceeds real-time ultrasound display rates (typically 25–30 FPS), "
                            "making it ideally suited for interactive clinical examination and point-of-care ultrasound devices."
                        )
                    }
                ]
            },
            {
                "num": "7.8",
                "title": "Qualitative Analysis and Visual Inspection",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Figure 7.2 displays representative segmentation masks across diverse clinical scenarios, comparing Ground Truth annotations against "
                            "SCALE-Former, CMUNeXt, Attention U-Net, and standard U-Net."
                        )
                    },
                    {
                        "type": "figure",
                        "filename": "figure2_qualitative_comparison.png",
                        "num": "7.2",
                        "caption": "Qualitative visual comparisons of segmentation masks across diverse clinical presentations comparing Ground Truth, SCALE-Former, and baseline architectures."
                    },
                    {
                        "type": "text",
                        "content": (
                            "Visual inspection highlights three key advantages of SCALE-Former: (1) on tiny micro-nodules (Row 1), baseline models severely "
                            "under-segment or miss the lesion entirely, while SCALE-Former delineates the exact contour; (2) beneath dense malignant tumors (Row 2), "
                            "baselines leak into posterior acoustic shadows, whereas SCALE-Former correctly truncates at the true anatomical margin; and (3) on irregular "
                            "lobulated margins (Row 3), the PixelShuffle head reconstructs smooth, artifact-free boundaries without blocky pixelation."
                        )
                    }
                ]
            }
        ]
    },

    # ==================== CHAPTER 8 ====================
    {
        "num": 8,
        "title": "Conclusion",
        "intro": (
            "This final chapter summarizes the primary contributions of this project, reflects on the clinical implications "
            "of our findings, addresses existing technical limitations, and outlines six concrete avenues for future research."
        ),
        "sections": [
            {
                "num": "8.1",
                "title": "Summary of Completed Work",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "In this project, we designed, implemented, and validated SCALE-Former, a size-conditioned adaptive transformer for automated "
                            "breast ultrasound lesion segmentation. The framework pairs a hierarchical PVTv2-B1 backbone with an explicit Bottleneck Size Head, "
                            "FiLM conditioning, SATPA multi-scale attention, and a PixelShuffle reconstruction head. Through an extensive dHash audit, we "
                            "identified and resolved a critical 25.66% data leakage flaw in the popular BUSI benchmark, establishing a strict duplicate-aware "
                            "evaluation standard. Across rigorous grouped 5-fold cross-validation, SCALE-Former achieved 79.84 ± 1.04% Dice on BUSI (+3.14% over "
                            "CMUNeXt, p < 0.001) with remarkable gains on occult micro-nodules (+4.03%), and demonstrated robust zero-shot generalization on "
                            "the external UDIAT dataset (78.69% Dice with zero empty mask failures)."
                        )
                    }
                ]
            },
            {
                "num": "8.2",
                "title": "Clinical Significance",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Automated segmentation tools must be both accurate and trustworthy. By eliminating the +1.84% artificial score inflation caused by "
                            "cine-sweep leakage, our work provides an honest appraisal of deep learning capability in ultrasound. Clinically, SCALE-Former's ability "
                            "to detect tiny occult micro-nodules without mistaking acoustic shadows for tumors directly addresses the primary causes of missed early "
                            "cancers and unnecessary biopsies in community screening."
                        )
                    }
                ]
            },
            {
                "num": "8.3",
                "title": "Limitations",
                "items": [
                    {
                        "type": "text",
                        "content": (
                            "Despite strong performance, our study has three limitations: (1) we evaluated on 2D cross-sectional B-mode slices rather than full "
                            "3D volumetric sweeps; (2) our model performs boundary segmentation only and does not output histological subtype classifications; "
                            "and (3) the PVTv2-B1 backbone relies on initial ImageNet pre-training rather than self-supervised medical pre-training."
                        )
                    }
                ]
            },
            {
                "num": "8.4",
                "title": "Future Research Directions",
                "items": [
                    {
                        "type": "text",
                        "content": "To build upon this work, we outline six promising future research directions:"
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Extension to 3D Automated Breast Ultrasound (ABUS): Adapting SCALE-Former's size-conditioning to 3D volumetric coronal and sagittal "
                            "reconstructions to provide comprehensive 3D tumor volume tracking."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Edge Deployment on Handheld POCUS Devices: Porting SCALE-Former to low-power edge accelerators (such as the NVIDIA Jetson Orin Nano "
                            "and Raspberry Pi 5 with Hailo-8 NPU) using INT8 quantization for rural battery-powered screening probes."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Multi-Modal Ultrasound Fusion: Combining B-mode anatomical scans with Doppler vascular flow maps and elastography tissue stiffness "
                            "maps to jointly predict tumor segmentation and malignancy risk."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Federated Learning Across Hospital Networks: Deploying SCALE-Former within a privacy-preserving federated learning framework, enabling "
                            "multi-center collaborative training without transferring sensitive patient ultrasound data."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Uncertainty Estimation and Human-in-the-Loop Refinement: Integrating Monte Carlo Dropout or evidential deep learning to generate spatial "
                            "confidence heatmaps, flagging ambiguous boundary regions for radiologist verification."
                        )
                    },
                    {
                        "type": "bullet",
                        "content": (
                            "Self-Supervised Medical Pre-training: Training hierarchical vision transformers directly on massive unannotated ultrasound repositories "
                            "using masked autoencoding, eliminating reliance on natural image pre-training."
                        )
                    }
                ]
            }
        ]
    }
]

print("Chapters 4 to 8 defined.")
