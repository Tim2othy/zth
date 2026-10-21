Progress:

`nn_1`:
Test error rate: 0.072
- Most basic
- uniform weight init
- fixed error weight
- one epoch


`nn_2`
Test error rate: 0.627
Changes
- He init
- light weight decay

The relu function halfs variance at each layer by cutting off the negative values, we counteract this by increasing variance and scaling based on layer size.

Weight decay improves stabilization and goes against overfitting.
