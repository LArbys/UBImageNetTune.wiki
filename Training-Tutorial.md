# Training Tutorial

We'll describe how to use the LArCV code and our custom Caffe to fine-tune a GoogLeNet model that has been trained by ImageNet to classify neutrino events from empty off-beam events.


## Setting up the environments

The following is software we need to setup for the training to work. On nudot, the script setup_env.sh should setup the environment variables in your shell. Note: you will probably have your own version of LArCV. Change config/setup_larcv.sh to point to it. (But please don't check the change into the repo.)

### CUDA

Libraries providing API to GPU so we can run code on them.  Required by Caffe.

* you can set it up using config/setup_cuda.sh

### ROOT 6

Inescapable.

* set it up using config/setup_root6.sh (if it's not already setup.)

### LArCV

[Repo.](https://github.com/LArbys/LArCV)

This is how we store the images along with meta data used as ground truth.

* you should have built your own version. Follow instructions on website.
* but there is a copy you can setup using config/setup_larcv.sh (edit this to point to your own LArCV copy).
* warning the default LArCV is my development copy and will change (and break) often


### Caffe LArbys

This is our custom caffe [link](https://github.com/LArbys/caffe).

* I maintain a "stable" copy that can be setup using config/setup_caffe_env.sh

## Running the training

Setting up the environment is probably the hardest part.

We will be using pretrained weights for GoogleNet.  It is located at /mnt/disk1/taritree/caffe_models/bvlc_googlenet.caffemodel.  For convenience, make a symlink to it:

    ln -s /mnt/disk1/taritree/caffe_models/bvlc_googlenet.caffemodel bvlc_googlenet.caffemodel

Note that training takes hours to days, maybe even weeks. We need to be able to disconnect to the terminal and do other things with our lives.  This is where a utility like `screen` comes in handy (or `nohup`).  I'll let it to you to figure out how to use them.

Once in a screen session (remember you'll have to setup your environment again by sourcing `setup_env.sh`).  To start the training run:

    caffe train -solver solver_rmsprop.prototxt -weights bvlc_googlenet.caffemodel

You'll see a lot of output. Stuff like this:


    I0803 22:48:29.655294 14763 caffe.cpp:219] Starting Optimization
    I0803 22:48:29.655308 14763 solver.cpp:279] Solving GoogleNet
    I0803 22:48:29.655311 14763 solver.cpp:280] Learning Rate Policy: inv
    I0803 22:48:29.659339 14763 solver.cpp:337] Iteration 0, Testing net (#0)
    I0803 22:48:36.443246 14763 solver.cpp:404]     Test net output #0: loss1/top-1 = 0.51
    I0803 22:48:36.443315 14763 solver.cpp:404]     Test net output #1: loss3/loss3 = 3.47291 (* 1 = 3.47291 loss)
    I0803 22:48:36.443325 14763 solver.cpp:404]     Test net output #2: loss3/top-1 = 0.51
    I0803 22:48:36.443333 14763 solver.cpp:404]     Test net output #3: uBloss1/loss1 = 0.773115 (* 0.3 = 0.231934 loss)
    I0803 22:48:36.443341 14763 solver.cpp:404]     Test net output #4: uBloss2/loss1 = 0.775098 (* 0.3 = 0.232529 loss)
    I0803 22:48:36.443348 14763 solver.cpp:404]     Test net output #5: uBloss2/top-1 = 0.49
    I0803 22:48:37.248733 14763 solver.cpp:228] Iteration 0, loss = 4.89485
    I0803 22:48:37.248782 14763 solver.cpp:244]     Train net output #0: loss2/loss1 = 0.756721 (* 0.3 = 0.227016 loss)
    I0803 22:48:37.248791 14763 solver.cpp:244]     Train net output #1: loss3/loss3 = 4.32175 (* 1 = 4.32175 loss)
    I0803 22:48:37.248796 14763 solver.cpp:244]     Train net output #2: loss3/top-1 = 0.5
    I0803 22:48:37.248802 14763 solver.cpp:244]     Train net output #3: uBloss1/loss1 = 1.15361 (* 0.3 = 0.346084 loss)
    I0803 22:48:37.248816 14763 sgd_solver.cpp:106] Iteration 0, lr = 0.0002
    I0803 22:48:53.979476 14763 solver.cpp:228] Iteration 20, loss = 23.7716
    I0803 22:48:53.979528 14763 solver.cpp:244]     Train net output #0: loss2/loss1 = 9.10038 (* 0.3 = 2.73012 loss)
    I0803 22:48:53.979537 14763 solver.cpp:244]     Train net output #1: loss3/loss3 = 14.0202 (* 1 = 14.0202 loss)
    I0803 22:48:53.979542 14763 solver.cpp:244]     Train net output #2: loss3/top-1 = 0.625
    I0803 22:48:53.979549 14763 solver.cpp:244]     Train net output #3: uBloss1/loss1 = 23.4045 (* 0.3 = 7.02135 loss)
    I0803 22:48:53.979557 14763 sgd_solver.cpp:106] Iteration 20, lr = 0.000199701`

What's going on?  At every so called iteration, batches of images are passed into the net. The average error, or loss, is calculated for that batch and is used to update the weights of the network using back-propagation.  The accuracy percentage is also provided for the batch. However, why are there three loss values?

GoogLeNet has three places in the network where it is asked to classify the image. The three places are roughly in the beginning, the middle, and the very end of the network. The idea is to develop good convolutional filters at all points of the network capable of classifying the event.  This kind of strategy is out of style now.  In any case, the error of the prediction is called the loss and the three predictions made by GoogLeNet are weighted, with the last prediction weighted the strongest.

This information is critical in determining how well your network is training. You'll want to see the loss fall over time and the accuracy (of both the training and testing set) move higher.  However, because we are randomly sampling images in batches, there will be some stochastic behavior in the loss and accuracy. We want to monitor these values over time.

Stop the training by using `CRTL-C`.

You'll see caffe make two files: X.caffemodel and X.solverstate.

The caffe model file contains the current parameter values of the network.  We'll use such files to configure a network after we're done training to evaluate images.  One can also use the values to initialize the weights for training, just like we did with the bvlc_googlenet.caffemodel file.  The solver state also stores information needed to continue training where one left off.  By typing `caffe` one can see the arguments needed to do such things.

OK. Now remove the files that were mode. We will restart the training, now sending all output into a text file:

    caffe train -solver solver_rmsprop.prototxt -weights bvlc_googlenet.caffemodel >& log_1a.txt

OK, go into another screen session. (A new shell session, another time to setup the environment.)  Use the script, `plot_training.py`, to make a PNG plotting the loss and accuracy.

   python plot_training.py log_1a.txt

After a couple of hours training, you should see something like


