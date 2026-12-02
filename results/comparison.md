| run                | model           |   val_acc |   val_f1 |   test_public_acc |   test_public_f1 |   test_own_acc |   test_own_f1 |   domain_gap_f1 |
|:-------------------|:----------------|----------:|---------:|------------------:|-----------------:|---------------:|--------------:|----------------:|
| effnet_noaug       | efficientnet_b0 |     0.987 |    0.987 |             1.000 |            1.000 |          0.500 |         0.474 |           0.526 |
| effnet_finetune    | efficientnet_b0 |     0.985 |    0.982 |             0.961 |            0.954 |          0.515 |         0.500 |           0.454 |
| mobilenet_finetune | mobilenet_v3    |     0.973 |    0.972 |             0.961 |            0.942 |          0.441 |         0.413 |           0.529 |
| effnet_sgd         | efficientnet_b0 |     0.967 |    0.964 |             0.843 |            0.867 |          0.500 |         0.489 |           0.378 |
| effnet_feature     | efficientnet_b0 |     0.862 |    0.866 |             0.667 |            0.564 |          0.441 |         0.425 |           0.139 |
| simple_cnn         | simple_cnn      |     0.849 |    0.851 |             0.833 |            0.800 |          0.221 |         0.156 |           0.644 |
| baseline_logreg    | baseline_logreg |     0.655 |    0.632 |             0.618 |            0.515 |          0.176 |         0.159 |           0.356 |