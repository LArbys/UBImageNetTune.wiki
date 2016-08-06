Here we describe how to do two tasks:

    1. Run MC events through a network in order to extract softmax scores and make a plot
    2. Train a network on some MicroBooNE MC data

All are done on Nudot.


## Setup Code

We will use Caffe and LArCV.  I will assume that you have LArCV installed.  We'll setup the environment to use an installation of caffe already on the computer.

Begin by getting the tutorial code:

     git clone https://github.com/LArbys/UBImageNetTune.git
     cd UBImageNetTune

We now assume we'll be in the UBImageNetTune directory. 

One can setup most of the software on nudot using

    source setup_env.sh

But to setup things individually or modify the setup to use your own copy of the dependencies, one can do the following.

First, setup ROOT (we use a copy on the computer). This should be setup by default. Try 'root -b'.  If not, run
  
     source config/setup_root6.sh

Next, setup Caffe

     source config/setup_caffe_env.sh

Next, we need to have LArCV. If you've installed it already, go to your LArCV folder and set it up.  

     cd [your LArCV folder]
     source config/configure.sh

Otherwise, build it (ROOT and caffe must be setup)

     git clone https://github.com/LArbys/LArCV.git
     cd LArCV
     source configure.sh
     make -j4
     cd ../

OK. If everything worked the following should work after typing in the commands

     caffe

You'll see:

     caffe: command line brew
     usage: caffe <command> <args>
     
     commands:
       train           train or finetune a model
       test            score a model
       device_query    show GPU diagnostic information
       time            benchmark model execution time

      Flags from tools/caffe.cpp:
        -gpu (Optional; run in GPU mode on given device IDs separated by ','.Use
          '-gpu all' to run on all available GPUs. The effective training batch
           size is multiplied by the number of devices.) type: string default: ""
        -iterations (The number of iterations to run.) type: int32 default: 50
        -model (The model definition protocol buffer text file.) type: string
           default: ""
        -sighup_effect (Optional; action to take when a SIGHUP signal is received:
           snapshot, stop or none.) type: string default: "snapshot"
        -sigint_effect (Optional; action to take when a SIGINT signal is received:
           snapshot, stop or none.) type: string default: "stop"
        -snapshot (Optional; the snapshot solver state to resume training.)
           type: string default: ""
        -solver (The solver definition protocol buffer text file.) type: string
          default: ""
        -weights (Optional; the pretrained weights to initialize finetuning,
          separated by ','. Cannot be set simultaneously with snapshot.)
          type: string default: ""

These are the commands to the caffe executable. To remind yourself of them in the future, just type 'caffe' again. That tested the caffe installation.

To test the LArCV installation

    run_processor

You should get this

    Usage: python /home/janet/LArCV/build/bin/run_processor CONFIG_FILE [LARCV_FILE1 LARCV_FILE2 ...]

Great. Now we should be all set.

## Tutorial 1: Run a trained network on MicroBooNE MC using caffe/LArCV

The goal will be to make a plot comparing the softmax neutrino score (the output of the event classifying network) distributions of true cosmic+MC neutrino images to true cosmic-only images for MC validation data.

We have a script to do this: analyze_test_data.py.  Open it up and check it out. Some important variables:

     ...
     nevents = 100 # number of events to run
     ...
     prototxt = "bvlc_googlenet_test.prototxt"
     ...
     # Input ROOT file
     rootfile="/mnt/disk1/production/v04/train_sample/pmt_weight_val.root" # Validation MC
     ...

Particularly important are the prototxt file and the input ROOT File. The prototxt file tells caffe how to assemble and configure a network.  If you open it up, you'll find the first block to be

     layer {
       name: "data"
       type: "ROOTData"
       top: "data"
       top: "label"
       root_data_param {
       batch_size: 20
        filler_config: "filler_testing.cfg"
        filler_name: "test"
        use_thread: false
       }
     }

This block configures the custom Caffe layer they we wrote to work with LArCV.  The 'filler_config' line gets passed to LArCV and configures it to read a LArCV ROOT file to get the images we pass to the net. So, to keep going down the rabbit hole, open up 'filler_testing.cfg'

     test: {
       Verbosity:    2
       EnableFilter: true
       RandomAccess: true
       InputFiles: ["/mnt/disk1/production/v04/train_sample/pmt_weight_val.root"]
       #InputFiles: ["/mnt/disk1/production/v04/train_sample/pmt_weight_bnb.root"]                                                                       
       #InputFiles: ["/mnt/disk1/production/v04/train_sample/pmt_weight_ext_part000b_wroi.root"] 
     ...

You'll see lines that specify the input file.  You need to make sure that this coordinates with the file listed in the analyze_test_data.py.  Why listed twice? The 'filler_testing.cfg' tells the network what file we are using.  But the analysis script also reads the input file and calculates the PE per event in the beam window.  We are attempting to collate the network score with this auxillary data for later analysis.  You might do something similar in the future (looking at momentum or energy of a particle or neutrino interaction versus the network neutrino score for example).

OK. Let's try running the script:

     python analyze_test_data.py

You'll see the script dump a bunch of output.  The first part is caffe setting itself up.  Later you'll see the output of the network scores per event being dumped out as well. It should look something like this:

    ...
    2220 1 1.0 1361.38000488
    7789 1.0 [ 0.  1.]
    7789 1 1.0 1262.07006836
    5790 1.0 [  4.89750528e-05   9.99951005e-01]
    5790 1 0.999951004982 549.380004883
    11549 0.0 [ 0.99716336  0.00283661]
    11549 0 0.00283660669811 31.0099983215
    2064 1.0 [ 0.  1.]
    2064 1 1.0 757.460021973
    nu fraction:  0.54


But in the end you'll get a root file, 'out_valpmtweight_netanalysis.root'. Note, you can modify the name of this root file using the 'out_tag' line in the analysis_test_data.py script. The script overwrites any existing ROOT file by default, so change the name if you don't want to lose your previous run.

Open this file with ROOT and then check out the contents:

     janet@nunet:~/UBImageNetTune$ root -b out_valpmtweight_netanalysis.root 
       ------------------------------------------------------------
      | Welcome to ROOT 6.04/14                http://root.cern.ch |
      |                               (c) 1995-2014, The ROOT Team |
      | Built for linuxx8664gcc                                    |
      | From tag v6-04-14, 3 February 2016                         |
      | Try '.help', '.demo', '.license', '.credits', '.quit'/'.q' |
       ------------------------------------------------------------
     
     root [0] 
    Attaching file out_valpmtweight_netanalysis.root as _file0...
    (class TFile *) 0x2f4c4e0
    root [1] .ls
     TFile**		out_valpmtweight_netanalysis.root	
     TFile*		out_valpmtweight_netanalysis.root	
      KEY: TTree	net;1	net output

Note that we typed in '.ls' into the ROOT interpreter command line to get a list of the ROOT file contents. ROOT files have a file-system like organization.

To get what's in the tree type

    net->Print()

There will be a branch for the network score, 'nuprob', and a branch which carries an integer for the label. For cosmic-only, the label is 0; for cosmic+neutrino, the label is 1.

### Tutorial One Exercise: 

#### One-A: repeat simple score plot
Write a script, either in pyROOT or CINT, to plot the neutrino score ('nuprob' branch) for a label of 0 and a label of 1.  Normalize both histograms by area. Overlay into the same plot. Note, the script is configured to only use 100 events. Change it to include 10000. Look at `nuscore_plot.png` for an example of what your plot should look like.

![Example Score](https://github.com/LArbys/UBImageNetTune/blob/master/pngs/nuscore_plot.png)

#### One-B: analyze truth quantities versus neutrino-score
The file we trained on was filtered to have clear CC-inclusive events, defined by (1) a clear muon and (2) at least one proton that had a certain energy.  How does this extend to a looser CC-inclusive sample?  Try running the code on: `/mnt/disk1/production/v04/train_sample/val.root`.  Use the particle ROI information to understand score versus 

  1. Neutrino energy
  2. Muon momentum
  3. Proton momentum
  4. Number of charged particles beyond the muon and proton (does a high final state vertex help or hurt the neutrino score?)
  5. True vertex (is being close to the wall a problem? How close?)
  6. 'winpe' branch which contains the number of photo-electrons in the beam window
  7. Energy deposited by muon
  8. Energy deposited by proton(s) 
  9. Anything else you can think of?

Note that one should use a cut for label==1.

These are all interesting questions, we would like to know. Some hints on how to do this.  Use `analyze_test_data.py` to get the neutrino score. Note that the output ROOT tree has an entry number branch. This corresponds to the entry number of the original LArCV ROOT file.  Use a LArCV code to analyze the contents of the LArCV file. Output it to a ROOT Tree. Either bring in the neutrino score in the LArCV code, or merge the two trees using PANDAS.