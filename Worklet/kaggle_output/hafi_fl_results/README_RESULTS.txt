HAFI-FL 6G final research-ready experiment package

RAW / PER-SEED EVIDENCE (retained; no cherry-picking):
- homogeneous benchmark results: every algorithm × dataset × seed × round
- convergence_per_seed.csv
- dropout_sweep_per_seed.csv
- network_stress_sweep_per_seed.csv
- noniid_severity_sweep_per_seed.csv
- hafi_reputation_ablation_per_seed.csv
- hafi_reputation_power_per_seed.csv
- hafi_cloud_weight_ablation_per_seed.csv
- heterogeneous_multimodal_all_rounds.csv
- heterogeneous_per_modality_fedavg_per_seed.csv
- heterogeneous_ecg_loss_ablation_per_seed.csv
- centralized_baseline_per_seed.csv
- learning_rate_tuning_per_candidate.csv
- result_completeness_audit.csv

SUMMARY:
- homogeneous_final_summary.csv
- paired_deltas_vs_fedavg.csv
- convergence_summary.csv
- centralized_baseline_summary.csv
- report_facing_metrics.csv
- matched_traffic_controls.csv

ROBUSTNESS:
- dropout_sweep.csv (3 seeds; 0–50%, includes required 20–30%)
- network_stress_sweep.csv (3 seeds; matched one-hop direct-cloud control; strict common end-to-end HAFI deadline plus labelled two-stage deadline sensitivity; partial edge aggregation)
- noniid_severity_sweep.csv (3 seeds)
- hafi_reputation_ablation.csv
- hafi_reputation_power_sweep.csv
- hafi_cloud_weight_ablation.csv
- partition_audit.csv

HETEROGENEOUS:
- heterogeneous_multimodal_summary.csv
- heterogeneous_round_network.csv
- heterogeneous_per_modality_fedavg_summary.csv
- heterogeneous_ecg_loss_ablation.csv
- heterogeneous_augmentation_ablation.csv
- heterogeneous_shared_vs_independent_trunk.csv
- heterogeneous_sanity.csv
- confusion matrices
- ag_news_linear_sanity.csv (deterministic single fit)

METHODOLOGY:
- FedAvg/FedAvg Top-K use a direct one-hop client→cloud path using the same access-link distribution as HAFI's client→edge hop.
- HAFI pays the additional edge→cloud hop; therefore cloud-facing traffic can decrease while total traffic increases.
- HAFI edges use a dynamically computed partial-aggregation wait budget derived from the strict common end-to-end deadline, estimated backhaul time, edge processing time and a guard interval. A labelled two-stage stress sensitivity provides independent stage budgets.
- Main HAFI cloud weighting is sample-mass; trust and mass_trust are explicit ablations, with the cloud default selected independently of reputation claims. Reputation remains an edge-level weighting mechanism.
- Reputation uses directional cosine agreement plus historical reliability and sharper power weighting; clean/corrupted reputation is logged.
- All algorithms use one common learning-rate candidate grid with validation-only selection, then frozen values.
- Personalized-FL uses FedPer-style shared-backbone/local-head training; the current global shared backbone is synchronized to every client after aggregation while local heads remain client-specific. It is compared using the same common global test set; client-local validation is separate.
- Top-K includes error feedback and is compared with FedAvg Top-K.
- ECG heterogeneous evaluation reports accuracy, macro-F1, balanced accuracy and minority-class recall; class-weighted ECG training is paired with the same matched per-modality control. Image shift/noise augmentation is implemented behind a flag and tested in a dedicated α=0.05 ablation. The heterogeneous model itself runs through the HAFI edge hierarchy.
- Negative deltas, failed deadlines, partial edges, under-target seeds and other unfavorable outcomes are preserved in raw outputs.
- result_completeness_audit.csv checks expected raw-record counts so missing results are surfaced rather than silently omitted.

Interpretation rule:
Do not claim a numerical mean difference is an accuracy improvement unless seed-level uncertainty supports it. Use matched controls and explicit failure/traffic metrics.
