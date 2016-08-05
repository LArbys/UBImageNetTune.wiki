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