Some random project ideas ranging from small studies to learn about our nets, to big speculative projects. Most ideas are probably bad.

1. Hyper-parameter optimization.  We don't really do this for sake of time right now.  But I saw this idea on a netflix [blog](http://techblog.netflix.com/2014/02/distributed-neural-networks-with-gpus.html). 

>One way to do this is to use a Bayesian Optimization approach where an algorithm’s performance with respect to a set of hyperparameters is modeled as a sample from a Gaussian Process. Gaussian Processes are a very effective way to perform regression and while they can have trouble scaling to large problems, they work well when there is a limited amount of data, like what we encounter when performing hyperparameter optimization. We use package spearmint to perform Bayesian Optimization and find the best hyperparameters for the Neural Network training algorithm. We hook up spearmint with our training algorithm by having it choose the set of hyperparameters and then training a Neural Network with those parameters using our GPU-optimized code. This model is then tested and the test metric results used to update the next hyperparameter choices made by spearmint.

2. vertex detection. instead of whole interactions ask network to detect vertices

3. track end detection. with vertices, this would provide us a basis for reconstruction

3. mark border hits and try training

4. systematically compare training without pmt-weight information and with

5. 3 plane cropping on the fly needed for 3-plane detection

6. map pixel correspondences using consistency loss function (maybe between planes, maybe even to 3D voxels)

7. golden channel masking. we've identified channels in the data that behave "abnormally". Including, also nonresponsive wires this is about 20 percent of the detector. But, if we only train with the good wires, can we mitigate data/MC disagreement?

8. use and image of hits, not the raw data. use gaushitfinder to define hit regions. mark them in an image with charge being pixel values in the hit regions. 

