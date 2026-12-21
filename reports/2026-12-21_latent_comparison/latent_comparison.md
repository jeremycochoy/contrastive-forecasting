# A rotation aligns the 3 L_align latents, not the 2 Timestral latents

The 2 Timestral latents also stay far from each other, and the quality measures give no single rank of the 5 models. The latent of a window: the state of its last context token, on the same 12,243 GIFT-Eval validation windows (our 4 runs at step 80k, and the published Timestral-5M weights).

![The latent of each model by domain: 2 PCA panels, then an LDA view](plots/views_domain.png)

![PCA of each latent by dataset: the datasets of a domain take their own regions](plots/pca_dataset.png)

![The latent of each model by frequency group](plots/views_frequency.png)

![The latent of each model by the count of the observed values](plots/views_observed.png)

The 3 terms of a dataset cut the same series at 3 points: a term score reads the cut, not the horizon.

![The latent of each model by term](plots/views_term.png)

## Quality

Timestral-5M, released forecasts best and scores lowest on every probe by series. Timestral, our run scores highest on every probe by series. At width 192, Timestral-5M, released has the highest RankMe, and Timestral, our run the lowest.

![GIFT-Eval scores next to RankMe and the dataset probe](plots/gift_eval_quality.png)

On held-out datasets, each latent stays above the frequency alone on 8 to 10 of the 10 splits, and the 5 models tie.

![The probes of each label on held-out series, and the domain probes on held-out datasets](plots/probes.png)

![Eigenvalues of the covariance of each latent, and RankMe after each layer](plots/spectrum.png)

## Similarity

No model has a second training seed: no difference goes to L_rep, to the encoder size or to the loss. The 2 Timestral models share one loss, with the same CKA as L_align and Timestral, our run.

![Linear CKA and mutual kNN alignment of each pair of latents](plots/similarity.png)

![Layer x layer CKA map of each pair of models](plots/cka_maps.png)

## Rotation

![Mean cosine, top-1 retrieval and R^2 of the rotation, next to the ridge reference and the null](plots/rotation.png)

Tables, limits and protocol: [latent_comparison.json](latent_comparison.json).
