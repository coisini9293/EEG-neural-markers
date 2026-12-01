Shanghai Science Seed International Exchange Program Selection Activity

Research Plan

Proposed Project Title: Quantifying the Calming Effects of Music Structure Using EEG Neural Markers

Proposed Discipline: Engineering

2026 Edition


I. Research Background

Music interventions are widely used to reduce tension and anxiety. In practice, however, effectiveness is often judged by subjective questionnaires and clinician experience. There is still a lack of repeatable, objective physiological indicators that can quantify calming efficacy and guide music design.

Electroencephalography (EEG) records electrical activity from the scalp and can provide spectral markers related to arousal and relaxation, such as alpha power, the beta/alpha ratio, and the theta/alpha ratio. These markers may help measure whether a piece of music truly produces a calming effect. At the same time, music research shows that structural parameters—especially tempo, rhythmic regularity, dynamics, and timbre—are among the most reliable predictors of calming responses. Evidence suggests that slow tempos (about 60–80 BPM), regular rhythms, soft dynamics, and smooth instrumental timbres tend to reduce physiological arousal and subjective stress.

This project therefore focuses on two linked problems. First, which controllable music structures produce a stable calming effect? Second, can EEG markers, together with subjective ratings, determine whether a newly generated piece of music is genuinely calming? The goal is not only to connect EEG to music listening, but to build a minimal closed loop: constrained music generation, human response measurement, calming-efficacy evaluation, and iterative refinement of music parameters. EEG is the measurement and feedback tool; the primary research target is the relationship between interpretable music structure and calming efficacy.

An open dataset (FACED) is used for method validation of EEG feature extraction and quality-control pipelines. Because FACED uses emotion-evoking videos rather than music, and differs in channel count and referencing from our 16-channel dry-electrode system, it cannot by itself prove music calming effects. Self-collected listening experiments on a low-cost acquisition platform are therefore required. Socially, the work aims to support more evidence-based music intervention, wearable feedback for calming efficacy, and a reproducible path from AI music generation to experimentally screened calming music.


II. Research Questions / Hypotheses / Engineering Goals / Expected Results

Research questions

1. Do different music structures (especially tempo and rhythmic regularity, with later extension to timbre brightness, harmonic tension, and dynamic range) produce measurable differences in calming efficacy?

2. Can EEG feature changes distinguish newly generated music with a calming effect from music with insufficient calming effect, and are these changes consistent with participants’ subjective calming ratings?

3. Can an evaluation framework that combines subjective change, EEG response, onset speed, maintenance, and repeatability judge whether newly generated music is effective, including music that was not used to establish the rules?

4. After feedback-driven revision of generation constraints, does the next round of music show better overall calming efficacy than unconstrained or pre-iteration music?

Hypotheses

H1: Different music structures produce measurable differences in calming efficacy. Constrained combinations of slow tempo and high rhythmic regularity will produce more stable calming effects than unconstrained generation or fixed baseline music.

H2: Changes in EEG features can distinguish newly generated music that has a calming effect from music with insufficient calming effect, and these changes will be consistent with participants’ subjective calming ratings. The calming direction and decision thresholds of candidate markers (e.g., alpha power, beta/alpha, theta/alpha) will be locked by literature and pilot testing, not presupposed before the formal experiment.

H3: After updating generation prompts and parameter constraints using EEG and subjective evaluation results, the next round of generated music will show higher composite calming efficacy than music generated without feedback iteration.

Engineering goals

1. Establish a controllable and traceable AI music generation workflow (prompt engineering and music generation API; no retraining of a generative model from scratch).

2. Maintain a reproducible EEG acquisition, quality-control, preprocessing, and statistics pipeline on a self-built 16-channel platform.

3. Build a composite calming-efficacy rubric combining subjective state, EEG response, onset speed, maintenance, and repeatability.

4. Complete a minimal closed loop of generation, measurement, evaluation, and regeneration, and output a set of experimentally screened calming music pieces.

Expected results

Within-subject comparisons across music conditions; correlations between EEG marker changes and subjective score changes; identification of more effective music-parameter combinations; validation that the evaluation method can be applied to newly generated music; and demonstration that feedback-iterated music outperforms pre-iteration music. Preliminary self-collected data and FACED-based method checks support feasibility, but formal conclusions require adequate sample size after pilot testing. Sample size, effect-size thresholds, and EEG decision cutoffs will be set by literature review and pilot results rather than assumed in advance.


III. Detailed Description

3.1 Materials list

Hardware: ESP32-S3 + LH001-99 (24-bit ADC) 16-channel acquisition board; BLE receiver; dry-electrode cap; reference electrodes (earlobe/mastoid); RLD electrode (unilateral lower leg/ankle; board RLD/RLD2 paralleled to one connection). Computers for stimulus presentation, questionnaire recording, and data storage.

Software: Device firmware; Python analysis stack (NumPy, SciPy, scikit-learn, and related tools); quality-control scripts; music generation script using a Suno API with optional theme assistance via a language-model API; local callback and download tools.

Stimuli: Constrained AI-generated instrumental music with controlled parameters (tempo; rhythmic regularity; later stages may include timbre brightness, harmonic tension, and dynamic range); unconstrained generated music; fixed calming-music baseline; silent resting baseline. Loudness and duration are standardized. Each clip’s prompt, parameters, version, and file ID are logged for traceability. Current experimental stimulus libraries are organized by coded parameter combinations (for example T/R/B/D levels).

Open-source reference data: FACED EEG features (DE/PSD) and self-report ratings for pipeline validation only.

Questionnaires: STAI-S (state anxiety), SAM (valence–arousal), GEMS-related music emotion items, and post-clip calming / liking / familiarity ratings as specified in the formal experiment questionnaire.

3.2 Experimental procedures, data acquisition, data sources, and division of work

Overall design: Within-subject comparisons are preferred so that each participant experiences multiple music conditions in randomized or counterbalanced order. Independent variables include tempo, rhythmic regularity, and generation mode (constrained vs. unconstrained vs. fixed baseline). Dependent variables include subjective anxiety/arousal/calming change, candidate EEG feature change, calming onset time, maintenance after music offset, and consistency across repeated tests. Controlled factors include music duration, playback volume, playback device and room environment, instructions, pre-session state, and presentation order.

Single-session flow (typical outline):

1. Informed consent and screening.

2. Baseline demographics and pre-session subjective scales (for example STAI-S and SAM).

3. Electrode placement, contact check, and resting-state EEG baseline.

4. Optional mild tension induction if required by the protocol, with intensity kept low.

5. Music condition playback with continuous EEG recording and event markers.

6. Immediate post-clip subjective ratings (anxiety/calming, valence–arousal, music emotion items as applicable).

7. Recovery-period EEG to assess maintenance.

8. Wash-out / rest to reduce carry-over.

9. Remaining music conditions in randomized or balanced order; selected conditions repeated for reliability.

10. Debriefing and rest as needed.

A full session is expected to last about 60–90 minutes, depending on the final number of conditions confirmed in the pilot.

Data sources: (a) self-collected EEG and questionnaire data from human participants listening to project stimuli; (b) FACED open data for analytical method checks only.

Student responsibilities: refine research questions; design and log music stimuli; run acquisition and quality control; extract features; conduct statistical analysis; maintain documentation and reports; iterate generation constraints based on evaluation results.

Adult sponsor / mentor responsibilities: ethics compliance and safety oversight; review of critical methods and result interpretation; guidance on human-participant rules before formal recruitment.

Ethics review and informed consent will be completed before formal participant recruitment.

3.3 Risks and safety

This is a non-invasive study. EEG recording uses surface electrodes only and does not deliver electrical current into the body. Potential discomforts include electrode pressure, mild skin irritation, fatigue from sitting still, and brief unease if mild emotion induction is used. Protective measures include clean electrode handling and fitting, voluntary participation with the right to withdraw at any time, limited induction intensity, rest after the session, and anonymized data handling. The project does not involve vertebrate animals, pathogenic agents, or hazardous chemicals beyond ordinary consumer electronic equipment used under adult supervision.

3.4 Data analysis

Preprocessing: notch filtering, band-pass filtering, artifact rejection, re-referencing, and exclusion of bad segments according to predefined quality criteria.

Features: extract theta, alpha, and beta band power; compute alpha power, beta/alpha, and theta/alpha as primary candidate markers. Exploratory analyses may include short sliding-window differential-entropy co-fluctuation network state occupancy.

Calming-efficacy evaluation: combine subjective state improvement, EEG response direction, onset speed, maintenance, and repeatability into a transparent composite score after pilot testing. Directions and scales of indicators will be aligned before weighting. Weights will be data-informed and reported together with sub-scores; opaque complex models will be avoided when sample size is limited.

Statistics: repeated-measures ANOVA with Greenhouse–Geisser correction when needed; Holm or Bonferroni adjustment for post hoc comparisons; Pearson (or Spearman if assumptions fail) correlations between EEG change and subjective change; participant as the independent unit of analysis. Formal significance criteria, minimal meaningful change, and EEG decision thresholds will be finalized after the pilot.


IV. Supplemental Information for Research Involving Human Participants

a. Participants

Healthy adult volunteers, planned age range approximately 18–30 years, with normal hearing and no major neurological disease history. Both male and female participants will be eligible. Racial or ethnic background is not a selection criterion and will be recorded only if needed for demographic description. Vulnerable populations (minors, pregnant persons, prisoners, or persons with disabilities requiring special protection) are not the target population. If minors were ever considered, guardian consent and additional ethics approval would be required; the current plan focuses on adults.

b. Recruitment

Participants will be recruited through voluntary channels such as school or community notices and word of mouth. Invitations will state that participation is voluntary, describe the approximate time commitment, and provide contact information for questions. No coercion or academic penalty for refusal will be used.

c. Methods

Participants complete informed consent, wear a dry-electrode EEG cap, undergo resting baseline recording, listen to multiple short music clips under controlled conditions, and complete standardized questionnaires before and after clips (STAI-S, SAM, and music-related calming / emotion items). EEG is recorded continuously during baseline, listening, and recovery. Session duration is about 60–90 minutes; frequency is typically one session per participant unless a reliability retest is scheduled.

d. Risk assessment

Physical risk is low (surface electrodes only). Psychological risk is low to mild (possible brief discomfort from mild tension induction or disliked music). Time cost is one experimental session. Social risk is minimal because data are de-identified. Risk controls include voluntary withdrawal, intensity limits, rest, and adult supervision. Potential benefits include contribution to evidence-based calming music design and possible personal insight into relaxation responses; societal benefit is improved objective evaluation of music interventions.

e. Privacy protection

Collected information may include age, sex, music-background items, questionnaire responses, and EEG recordings linked to a participant code rather than a real name. Identifiers are separated from research data. Access is limited to the student researcher and supervising adults who need the data for analysis. Data are stored on controlled local or project storage and will be retained or destroyed according to ethics requirements. Results will be reported in aggregate form without identifying individuals.

f. Informed consent

Consent materials will explain the research purpose, procedures, expected duration, possible discomforts, data use, voluntary participation, and the right to withdraw at any time without penalty. Participants may ask questions before signing. Recording and analysis begin only after consent is obtained.


V. References (Core)

Chen, J., et al. (2023). A large finer-grained affective computing EEG dataset. Scientific Data. (FACED)

Shen, X., et al. (2022). Contrastive learning of subject-invariant EEG representations. IEEE Transactions on Affective Computing. (CLISA)

Juslin, P. N. (2019). Musical emotions explained. Annual Review of Psychology, 70, 417–449.

de Witte, M., Spruit, A., van Hooren, S., Moens, E., & Stams, G. J. (2020). Effects of music interventions on stress-related outcomes: A systematic review and two meta-analyses. Health Psychology Review, 14(2), 294–324.

Bernardi, L., et al. (2006). Cardiovascular, cerebrovascular, and respiratory changes induced by different types of music in musicians and non-musicians. Heart.

Thoma, M. V., et al. (2013). The effect of music on the human stress response. PLOS ONE.

Spielberger, C. D. (1983). Manual for the State-Trait Anxiety Inventory (STAI).

Bradley, M. M., & Lang, P. J. (1994). Measuring emotion: The Self-Assessment Manikin and the Semantic Differential. Journal of Behavior Therapy and Experimental Psychiatry.

Zentner, M., Grandjean, D., & Scherer, K. R. (2008). Emotions evoked by the sound of music: Characterization, classification, and measurement. Emotion.

ISEF International Rules & Guidelines (human participants and ethics).
