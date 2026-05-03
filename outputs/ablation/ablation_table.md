| dataset | task | model | utility_metric | sdmetrics_overall | corr_error | marginal_cont_ks_mean | marginal_cat_js_mean | utility | support_hard_sparsity | support_nnz_per_feature | basis_entropy_mean | basis_dominant_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| covertype | classification | FGKAN-CTGAN | tstr_auc | 0.8114 | 2.7409 | 0.1936 | 0.0674 | 0.7863 | 0.5838 | 7.4909 | 0.7143 | 0.7033 |
| covertype | classification | FGKAN-TVAE | tstr_auc | 0.9458 | 0.5488 | 0.0403 | 0.0042 | 0.9266 | 0.7192 | 5.0545 | 0.3076 | 0.8751 |
| covertype | classification | FGKAN-TabDDPM | tstr_auc | 0.9514 | 0.3567 | 0.0354 | 0.0008 | 0.9286 | 0.8424 | 2.8364 | 0.2398 | 0.9378 |
| covertype | classification | FGMLP | tstr_auc | 0.7034 | 2.1440 | 0.1704 | 0.0623 | 0.4386 | 0.6495 | 6.3091 |  |  |
| covertype | classification | No Gate (CTGAN) | tstr_auc | 0.8892 | 1.6678 | 0.1410 | 0.0029 | 0.7805 |  |  |  |  |
| covertype | classification | No Gate (TVAE) | tstr_auc | 0.9585 | 0.5676 | 0.0315 | 0.0004 | 0.9214 |  |  |  |  |
| covertype | classification | No Gate (DDPM) | tstr_auc | 0.9582 | 0.1217 | 0.0204 | 0.0002 | 0.9294 |  |  |  |  |
| covertype | classification | Uniform Basis (CTGAN) | tstr_auc | 0.7355 | 2.0227 | 0.1497 | 0.0917 | 0.7654 | 0.5970 | 7.2545 | 1.0986 | 0.3333 |
| covertype | classification | Uniform Basis (TVAE) | tstr_auc | 0.9593 | 0.4446 | 0.0360 | 0.0027 | 0.9212 | 0.7283 | 4.8909 | 1.0986 | 0.3333 |
| covertype | classification | Uniform Basis (DDPM) | tstr_auc | 0.9515 | 0.2760 | 0.0356 | 0.0008 | 0.9281 | 0.8394 | 2.8909 | 1.0986 | 0.3333 |
| covertype | classification | No RCM (CTGAN) | tstr_auc | 0.7455 | 1.4024 | 0.1940 | 0.0870 | 0.7935 | 0.6202 | 6.8364 | 0.6208 | 0.7571 |
| covertype | classification | No RCM (TVAE) | tstr_auc | 0.9518 | 0.6196 | 0.0408 | 0.0032 | 0.9239 | 0.7182 | 5.0727 | 0.3082 | 0.8739 |
| covertype | classification | No RCM (DDPM) | tstr_auc | 0.9458 | 0.3768 | 0.0274 | 0.0009 | 0.9270 | 0.8364 | 2.9455 | 0.2511 | 0.9329 |
| nyc_airbnb | regression | FGKAN-CTGAN | tstr_r2 | 0.5656 | 1.5289 | 0.2439 | 0.0827 | -0.6868 | 0.5000 | 4.0000 | 0.8079 | 0.6468 |
| nyc_airbnb | regression | FGKAN-TVAE | tstr_r2 | 0.7838 | 0.7262 | 0.0618 | 0.0065 | 0.1115 | 0.4773 | 4.1818 | 0.3456 | 0.8634 |
| nyc_airbnb | regression | FGKAN-TabDDPM | tstr_r2 | 0.7015 | 0.6901 | 0.1758 | 0.0053 | 0.1096 | 0.7955 | 1.6364 | 0.3160 | 0.9168 |
| nyc_airbnb | regression | FGMLP | tstr_r2 | 0.5401 | 1.5748 | 0.2619 | 0.0808 | -0.1010 | 0.5568 | 3.5455 |  |  |
| nyc_airbnb | regression | No Gate (CTGAN) | tstr_r2 | 0.5997 | 1.1937 | 0.1593 | 0.0933 | -0.0427 |  |  |  |  |
| nyc_airbnb | regression | No Gate (TVAE) | tstr_r2 | 0.8291 | 0.7214 | 0.0722 | 0.0087 | 0.1087 |  |  |  |  |
| nyc_airbnb | regression | No Gate (DDPM) | tstr_r2 | 0.7456 | 0.4724 | 0.1178 | 0.0035 | 0.1151 |  |  |  |  |
| nyc_airbnb | regression | Uniform Basis (CTGAN) | tstr_r2 | 0.5776 | 1.6939 | 0.2764 | 0.0572 | -0.0747 | 0.5114 | 3.9091 | 1.0986 | 0.3333 |
| nyc_airbnb | regression | Uniform Basis (TVAE) | tstr_r2 | 0.7567 | 0.6450 | 0.0688 | 0.0095 | 0.1055 | 0.5682 | 3.4545 | 1.0986 | 0.3333 |
| nyc_airbnb | regression | Uniform Basis (DDPM) | tstr_r2 | 0.7219 | 0.4917 | 0.1489 | 0.0040 | 0.1034 | 0.7841 | 1.7273 | 1.0986 | 0.3333 |
| nyc_airbnb | regression | No RCM (CTGAN) | tstr_r2 | 0.5558 | 1.5661 | 0.2783 | 0.0752 | 0.0456 | 0.5341 | 3.7273 | 0.7991 | 0.6475 |
| nyc_airbnb | regression | No RCM (TVAE) | tstr_r2 | 0.7915 | 0.6971 | 0.0663 | 0.0079 | 0.0965 | 0.6250 | 3.0000 | 0.1627 | 0.9448 |
| nyc_airbnb | regression | No RCM (DDPM) | tstr_r2 | 0.7079 | 0.5428 | 0.1882 | 0.0039 | 0.1078 | 0.7955 | 1.6364 | 0.3217 | 0.9107 |
