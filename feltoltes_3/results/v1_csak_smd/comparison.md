| run                | model           |   val_acc |   val_f1 |   test_public_acc |   test_public_f1 |   test_own_acc |   test_own_f1 |   domain_gap_f1 |
|:-------------------|:----------------|----------:|---------:|------------------:|-----------------:|---------------:|--------------:|----------------:|
| mobilenet_finetune | mobilenet_v3    |     0.987 |    0.977 |             0.912 |            0.863 |          0.176 |         0.116 |           0.747 |
| effnet_finetune    | efficientnet_b0 |     0.987 |    0.974 |             0.990 |            0.985 |          0.132 |         0.100 |           0.885 |
| simple_cnn         | simple_cnn      |     0.957 |    0.926 |             0.902 |            0.832 |          0.118 |         0.099 |           0.733 |
| effnet_feature     | efficientnet_b0 |     0.857 |    0.801 |             0.814 |            0.778 |          0.176 |         0.164 |           0.613 |
| baseline_logreg    | baseline_logreg |     0.853 |    0.799 |             0.833 |            0.761 |        nan     |       nan     |         nan     |