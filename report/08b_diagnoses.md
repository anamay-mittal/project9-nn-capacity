# 8b. Controlled diagnoses D1, D2, D4, D5 and D6

D1/D5 retain their original M3 evidence. D2 is the new optimization experiment;
D4/D6 diagnose the two overfitting cells using selected regularization, more
data and negative controls. The same teacher, sampling streams and model code
are used. Seed pairs match within each contrast.

| Case | Suspected cause | Interventions | Negative control |
|---|---|---|---|
| D1 | Synthetic student too narrow | Widen 4 to 16/32 | More epochs, more samples |
| D2 | Too little optimization | Increase compute, validation-selected rate | More width at low compute |
| D4 | Synthetic overfitting | Selected weight decay/early stopping, more samples | More epochs |
| D5 | Fashion-MNIST narrow hidden layer | Widen 2 to 16 | More epochs |
| D6 | Fashion-MNIST overfitting | Selected regularization, more samples | More width |

![F10: paired intervention and control evidence](figures/F10_diagnoses.png)

D2 plots training MSE because optimization targets training fit. Other panels
plot the relevant held-out metric. Higher accuracy is better; lower MSE is
better. Intervals are over three data-seed differences after averaging the two
initializations. Metrics in the table are MSE or accuracy percent, as labelled;
accuracy difference intervals are stored as fractions in the numerical source.

| Case | Base measure | Base train metric | Base test metric | Base stopping outcomes |
|---|---|---|---|---|
| D1 | mse | 0.0693 ± 0.0008 | 0.0711 ± 0.0010 | {'max_budget': 6} |
| D2 | mse | 0.0306 ± 0.0021 | 0.0940 ± 0.0040 | {'max_budget': 6} |
| D4 | mse | 0.0010 ± 0.0005 | 0.1195 ± 0.0161 | {'max_budget': 6} |
| D5 | accuracy | 39.1500 ± 0.9042 | 36.2567 ± 0.9264 | {'max_budget': 6} |
| D6 | accuracy | 100.0000 ± 0.0000 | 74.1450 ± 0.4451 | {'max_budget': 6} |

| Case | Change | Measure | Train metric | Test metric | Test change and 95% CI | Train change and 95% CI |
|---|---|---|---|---|---|---|
| D1 | width16 | mse | 0.0489 ± 0.0009 | 0.0528 ± 0.0008 | -0.01832 [-0.01937, -0.01728] | -0.02039 [-0.02070, -0.02008] |
| D1 | width32 | mse | 0.0457 ± 0.0012 | 0.0568 ± 0.0013 | -0.01437 [-0.01589, -0.01284] | -0.02360 [-0.02483, -0.02237] |
| D1 | more_steps | mse | 0.0688 ± 0.0004 | 0.0704 ± 0.0002 | -0.00073 [-0.00341, 0.00195] | -0.00047 [-0.00259, 0.00165] |
| D1 | more_data | mse | 0.0686 ± 0.0005 | 0.0698 ± 0.0007 | -0.00139 [-0.00385, 0.00107] | -0.00072 [-0.00369, 0.00225] |
| D2 | more_budget | mse | 0.0058 ± 0.0006 | 0.1592 ± 0.0194 | 0.06519 [0.02692, 0.10346] | -0.02471 [-0.03123, -0.01819] |
| D2 | tuned_rate | mse | 0.0556 ± 0.0032 | 0.0856 ± 0.0004 | -0.00844 [-0.01854, 0.00167] | 0.02508 [0.01984, 0.03031] |
| D2 | more_width | mse | 0.0682 ± 0.0052 | 0.0827 ± 0.0002 | -0.01130 [-0.02126, -0.00134] | 0.03760 [0.02599, 0.04921] |
| D4 | weight_decay | mse | 0.0389 ± 0.0051 | 0.1149 ± 0.0092 | -0.00462 [-0.02723, 0.01800] | 0.03790 [0.02532, 0.05048] |
| D4 | early_stopping | mse | 0.0556 ± 0.0134 | 0.1055 ± 0.0052 | -0.01396 [-0.04113, 0.01320] | 0.05462 [0.02025, 0.08899] |
| D4 | more_data | mse | 0.0017 ± 0.0001 | 0.1436 ± 0.0105 | 0.02409 [-0.01416, 0.06234] | 0.00071 [-0.00023, 0.00164] |
| D4 | more_steps | mse | 0.0000 ± 0.0000 | 0.1243 ± 0.0161 | 0.00485 [0.00322, 0.00648] | -0.00100 [-0.00219, 0.00020] |
| D5 | width16 | accuracy | 92.3833 ± 0.6825 | 72.9367 ± 0.2297 | 0.36680 [0.34345, 0.39015] | 0.53233 [0.51292, 0.55175] |
| D5 | more_steps | accuracy | 39.6167 ± 1.5671 | 36.0333 ± 0.8233 | -0.00223 [-0.00864, 0.00418] | 0.00467 [-0.01229, 0.02162] |
| D6 | weight_decay | accuracy | 92.6667 ± 2.7739 | 73.8783 ± 0.5831 | -0.00267 [-0.00627, 0.00094] | -0.07333 [-0.14224, -0.00443] |
| D6 | early_stopping | accuracy | 97.3889 ± 1.2285 | 73.3750 ± 0.3196 | -0.00770 [-0.01301, -0.00239] | -0.02611 [-0.05663, 0.00441] |
| D6 | more_data | accuracy | 100.0000 ± 0.0000 | 79.7617 ± 0.4007 | 0.05617 [0.04233, 0.07000] | 0.00000 [0.00000, 0.00000] |
| D6 | more_width | accuracy | 100.0000 ± 0.0000 | 74.2733 ± 0.5396 | 0.00128 [-0.00107, 0.00363] | 0.00000 [0.00000, 0.00000] |

For D2, increasing compute changed mean train MSE from 0.03055
to 0.00584, and test MSE from 0.09403 to
0.15921. The validation-selected low-budget rate is
0.003. Better training optimization does not guarantee
better generalization. Rates/penalties are frozen before this test evaluation.

Every diagnosis requires intervention, negative-control and convergence evidence
together. A beneficial intervention alone does not prove a unique cause.
Regularization and more data can help even with optimization remaining. Wider
models at fixed epochs spend more compute; wider models at equal compute get
fewer steps. The D2 width control uses equal MAdds, while D4/D6 data controls
use equal epoch caps. C uses validation stopping. These differences are reported
rather than concealed as pure capacity effects. Original D1/D5 and the new
completion study have separate freeze commits and are not pooled replications.
