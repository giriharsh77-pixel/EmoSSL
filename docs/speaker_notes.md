# EmoSSL: Speaker notes

Speaker notes for the 12-slide deck *EmoSSL: Self-Supervised Transformers vs. an LSTM-Transformer Baseline for Speech Emotion Recognition*.

Results are from the improved run on RAVDESS, actor-wise 5-fold, with the reported models selected on validation UAR. Fill in the [bracketed] greeting on slide 1 before presenting.

## Slide 1: EmoSSL

*Deep learning project · Speech emotion recognition*

Good [morning/afternoon]. My project is called EmoSSL, short for Emotion recognition with Self-Supervised Learning. The target is a 2022 IEEE Access paper by Andayani and colleagues that recognises emotion from speech with an LSTM followed by a Transformer encoder, on MFCC features, and reports 75.62% accuracy on RAVDESS. The headline: on speaker-independent folds, a frozen WavLM Large speech transformer with a small ensemble of trained heads reaches 79.88% accuracy. That is 31 points above the paper’s model re-trained on exactly the same folds, on every fold, and 4.3 points above the number the paper publishes. Every number in this deck is measured; I’ll also be clear about which comparison is rigorous and which is only indicative.

## Slide 2: Beat a published baseline, under a fair protocol

*The goal*

The goal has three parts. First, a concrete target: a peer-reviewed 2022 paper with a clearly described LSTM-based model and a published accuracy we can aim at. Second, we don’t just compare against the number printed in the paper — we re-implement the paper’s model and train it on exactly the same data splits as our own models. That gives an apples-to-apples comparison on every metric, not only the one the paper reports. Third, “beating it” has to be measurable: we report eight metrics, compare fold by fold, and run a paired significance test. If our model only wins on one lucky split, the table will show it.

## Slide 3: Hybrid LSTM-Transformer on MFCC features

*The target paper*

This is the paper we’re targeting: Andayani, Theng, Tsun and Chua, published in IEEE Access in 2022. Their pipeline extracts MFCCs — Mel-frequency cepstral coefficients, a hand-crafted summary of the spectrum — and feeds them into an LSTM followed by a Transformer encoder, which outputs the emotion class. They report 75.62% accuracy on RAVDESS and 72.49% on a language-independent set. RAVDESS is our primary target, so 75.62% is the number to beat. One important caveat: the abstract doesn’t say whether their split is speaker-independent. If it was a random split, the same actor can appear in both training and test, which makes the task easier. I’ll come back to how we handle that on the protocol slide.

## Slide 4: Hypothesis

*Hand-crafted MFCCs and a model trained from scratch on 1,440 clips leave room that a pretrained speech transformer can take.*

Here’s the hypothesis, and I want to be clear it is a hypothesis. The baseline has two limits. Its input is MFCCs, a fixed hand-designed feature. And its LSTM and Transformer are trained from scratch on RAVDESS, which has only 1,440 speech clips. Self-supervised speech models like WavLM, HuBERT and wav2vec 2.0 work differently: they are pretrained on large amounts of unlabelled speech, so they arrive already knowing a lot about how speech sounds. Our bet is that this pretrained knowledge transfers to emotion and lets us beat the baseline even with a small labelled dataset. The rest of the deck is about testing that bet fairly.

## Slide 5: Small, public, acted speech

*The data*

RAVDESS is small and freely available, which is exactly what makes this a good project for a single GPU. Its speech portion has 1,440 clips: 24 professional actors, 12 female and 12 male, each recording 60 trials. There are eight emotions: neutral, calm, happy, sad, angry, fearful, disgust and surprised. Neutral has 96 clips and every other emotion 192, because neutral has no strong-intensity version; that imbalance is why we also report unweighted accuracy. After silence trimming the clips average 1.9 seconds, and the audio-only zip is about 200 megabytes. It is also the dataset on which the paper reports its 75.62%. One property matters for fairness: every actor says the same two sentences, so the words carry no emotion information. The model has to rely on how things are said.

## Slide 6: How the project fits together

*Architecture*

This is the architecture of the whole project, left to right. On the left is the data path: the 1,440 RAVDESS speech clips are resampled to 16 kilohertz mono and trimmed of silence, then split into five folds by actor, so test speakers are never heard in training; 15% of the training actors are also held back as a validation set. In the middle are the three models, all trained on exactly those folds. The grey one is the paper’s model as we re-implemented it: 40 MFCCs into a two-layer bidirectional LSTM, a two-layer Transformer encoder and a classifier. The two orange ones are ours. The frozen WavLM Large is never trained; we take the mean and standard deviation of each of its layers over time and train three small heads, averaging their predictions. The fine-tuned WavLM Base Plus first trains only a head, then its top six layers. On the right, the best of eight variants in each family is chosen on validation speakers only, all models are scored with eight metrics compared fold by fold, and the result is one comparison table against the paper’s model and its published 75.62%.

## Slide 7: The two models we report

*Our transformer models*

These are the two models we report, one from each family. The frozen model never changes WavLM Large at all. We pass every clip through it once and, for each of its 25 hidden states (the convolutional output plus 24 transformer layers), store the mean and the standard deviation of the output over time. Three small heads, each trained with a different random seed, learn how much to trust each layer and classify; we average their predicted probabilities. The fine-tuned model takes the more expensive route with WavLM Base Plus: first a short linear probe with the encoder frozen, so the new head starts sensible, then we train only the top six of its twelve layers with a small learning rate, with time masking as augmentation, and with pooling that ignores padding. Neither was picked by looking at test results: we ran eight variants, and in each family we kept the one with the best average score on held-out validation speakers.

## Slide 8: No speaker in both training and test

*A fair protocol*

Fairness is the part that makes this result worth anything, so we built four rules into the code. One: five-fold cross-validation grouped by actor, so a test fold only ever contains speakers the model has never heard. That’s harder than a random split, but it’s what a real deployment looks like. Two: every choice — the best epoch, and which of our model variants to report — is made on a validation set carved from the training actors, never on the test fold. Three: every model sees exactly the same folds and the same preprocessing, and the MFCC normalisation for the baseline is computed from training data only, to avoid leakage. Four: because the paper’s abstract doesn’t state its split, we also support its likely protocol, a random split, so we can compare against its published 75.62% on equal terms. We’ll report both.

## Slide 9: Eight metrics, paired by fold

*What we measure*

Accuracy alone can hide a lot, so the comparison table reports eight metrics. Unweighted accuracy, or UAR, averages recall over the classes, so a model can’t look good by favouring common emotions. Macro F1, precision and recall do the same for each class; weighted F1 weights by class size; Cohen’s kappa and the Matthews correlation coefficient correct for chance agreement. Then come the paired comparisons: how much we gain over the paper’s published accuracy, how much over the re-implemented model on each fold, how many folds we win, and a Wilcoxon signed-rank test. A quick honesty note on that test: with only five folds, the smallest p-value it can produce is 0.0625, so it can never reach 0.05. More paired runs would need more fold splits. Finally, cost: parameters and training time, because a win that costs a hundred times the compute is a different kind of win.

## Slide 10: 79.88%: +31.0 points on 5 of 5 folds

*Results · RAVDESS, actor-wise 5-fold · selected on validation*

Here are the results on RAVDESS with the actor-wise five-fold protocol. The rigorous comparison is the paired one: the paper’s model, re-implemented and trained on exactly the same folds, reaches 48.88% accuracy; our frozen WavLM Large reaches 79.88%. That is 31.0 points higher on average, between 28.7 and 33.3 points on each individual fold, and every other metric moves the same way: unweighted accuracy goes from 47.66 to 80.09, and Cohen’s kappa from 0.41 to 0.77. Our fine-tuned WavLM Base Plus also wins on all five folds, by 21.5 points, but stays below the frozen model. Against the paper’s own published 75.62%, our model is 4.26 points higher, and above it on four of the five folds. I present that as indicative rather than proof, because the paper doesn’t state its split and our re-run of its model scored much lower than it reports.

## Slide 11: What raised the score

*How we beat it*

So how did we beat the baseline, and what actually made the difference? This table lists all eight variants, every one trained and tested on the same five folds. Three things helped. The biggest by far is the backbone: going from WavLM Base Plus to WavLM Large, with everything else the same, adds between 3.7 and 4.7 points of test accuracy. Averaging three heads trained with different seeds added about one point over the single head from our first run. Adding the standard deviation to the pooling made almost no difference on Base Plus and slightly lowered test accuracy on Large. For fine-tuning, training only the top six layers after a linear probe edged out the first run’s full fine-tuning, while training only the top four layers was clearly worse. One honest detail: WavLM Large with mean pooling actually scored higher on the test folds, 80.80 against 79.88, but slightly lower on validation, so by our rule it wasn’t the one we report. Choosing by test score would have inflated the result.

## Slide 12: Result and limits

*Summary*

To sum up. Our frozen WavLM Large reaches 79.88% accuracy and 80.09% unweighted accuracy on speakers it never heard in training. That is 31 points above the paper’s model trained on exactly the same folds, ahead on all five, and 4.26 points above the 75.62% the paper publishes. The limits: the paper doesn’t state its split, so the comparison with its published number is indicative; our re-run of its model scored 26.7 points below that number; we used one fold split, where 0.0625 is the lowest p-value possible; and fine-tuning stayed below the frozen model. Thank you — happy to take questions.
