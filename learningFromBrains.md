The repo - https://github.com/UnResolvedExpression/learningFromBrains

Work term report - https://docs.google.com/document/d/1jdaW0SPyNDUwNIzbb1TVd_Herk3dUPTkz6V7O0droEA/edit?usp=sharing

Research question
Can we create a dictionary of the brain's connectome at each time point that includes information not included by the DIFUMO system (https://www.sciencedirect.com/science/article/pii/S1053811920306121)?

Proposed solutions
We will train an encoder in a self supervised representation learning style (SSRL). We will then pass n (n>1024 hopefully) samples through this encoder with no masking and choose the 1024 encoded samples that best represent the set of n encoded samples. Perhaps PCA or such a technology can be experimented with instead of choosing 1024 samples.

Project quickstart
install the conda enviroment. This can be accomplished using the requirements.txt, enviroment.yml, or by attempting to run the training and installing the dependencies. From there you can conveniently run the training using scripts such as "upstreamRun.py" or by visiting the ReadMe and copying a run command. From there you may continue debugging the program and bringing it towards either downstream training or towards outputting the samples in upstream training,

Pipeline Summary
We leverage the learningfrombrains (https://arxiv.org/pdf/2206.11417.pdf) repo which uses DIFUMO in a Casual Sequence Modeling (CSM) training style on a gpt-2 transformer. The downstream performance of this transformer will hopefully increase, indicating that new information was brought in by our dictionary implementation. Whenever a sample is loaded into preprocessing, its meta information if used to call in a corresponding sample from the encoder.
The encoder is trained in a SSRL fashion with a context prediction task, masking the sample and then training off the MSE. The SSRL is taken from a personal project (https://github.com/UnResolvedExpression/SelfSupervisedFeatureLearning). That repo includes a README that explains the project as well.

Pipeline
Upstream training
Tarfiles - train_dataset - make_trainer - train()
Tarfiles - dataset -make_dataloader - preprocess_sample (where we pull in NI data) - webdataset object - torchDataloader - BaseDataset 

How does the hcp_dataprep work?
The tasks get labels such as fear or neut
Mental_state_label_mapping is a dictionary which maps the tasks to a numpy array
We get ds_layout from preprocessor
Within preprocessor we have {
       if derivatives_path is None:
            derivatives_path = [
                'fmriprep-20.2.3/fmriprep/',
                'fmriprep-20.2.0/fmriprep/',
                'fmriprep/',
                'HCPpipelines/fMRIVolume/'
            ]
} 
For each task, for each run, we get the subject derivative files
Then we go to preprocess_bold
We get filters from some “markers”  ['ses', 'task', 'acq', 'ce', 'rec', 'dir', 'echo', 'part', 'run']:, these are the markers
We then use these filters to get_subject_deriv_files and make the confounds
confounds_file = self.get_subject_deriv_files(
            subject=sub,
            filters=filters
        )
        confounds = self.confounds.load(bold_path) if len(confounds_file) > 0 else None


When loading the fmri files, we shortly after resample according to this template
self.template = nb.load(
            tflow.get(
                'MNI152NLin2009cAsym',
                desc=None,
                resolution=resolution,
                suffix='T1w'
            )
        )
We then mask the image using this nilearn function
return self.fit().transform(imgs, confounds=confounds,
                                    sample_mask=sample_mask)

Troubleshooting tickets

Daily update Blog
14/12/22
Today I tried to install pytorch and ran out of memory to do so. I tried to run the upstream training but it seemed that I could not access my enviroment
(LFBplswork) [mmajjani@lin2 learning-from-brains]$ python upstreamRun.py
Traceback (most recent call last):
  File "/space_lin2/mmajjani/learning-from-brains/scripts/train.py", line 53, in <module>
    from src.batcher import make_batcher
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/__init__.py", line 3, in <module>
    from src import batcher
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/batcher/__init__.py", line 1, in <module>
    from src.batcher.make import make_batcher
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/batcher/make.py", line 3, in <module>
    from src.batcher.base import BaseBatcher
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/batcher/base.py", line 9, in <module>
    from src.ni import ni
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/ni.py", line 17, in <module>
    import mne
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/mne/__init__.py", line 22, in <module>
    from .utils import (set_log_level, set_log_file, verbose, set_config,
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/mne/utils/__init__.py", line 9, in <module>
    from .check import (check_fname, check_version, check_random_state,
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/mne/utils/check.py", line 20, in <module>
    from ..fixes import _median_complex, _compare_version
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/mne/fixes.py", line 978, in <module>
    def bincount(x, weights, minlength):  # noqa: D103
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/numba/core/decorators.py", line 214, in wrapper
    disp.enable_caching()
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/numba/core/dispatcher.py", line 812, in enable_caching
    self._cache = FunctionCache(self.py_func)
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/numba/core/caching.py", line 610, in __init__
    self._impl = self._impl_class(py_func)
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/numba/core/caching.py", line 347, in __init__
    raise RuntimeError("cannot cache function %r: no locator available "
RuntimeError: cannot cache function 'bincount': no locator available for file '/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/mne/fixes.py'
Here is the error
I tried to get an upstream trained model so I could try some downstream training tomorrow, though I got this error
Traceback (most recent call last):
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\train.py", line 1087, in <module>
    trainer = train()
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\train.py", line 294, in train
    test_prediction = trainer.predict(test_dataset)
  File "C:\Users\ghait\miniconda3\envs\lFB\lib\site-packages\transformers\trainer.py", line 2282, in predict
    output = eval_loop(
  File "C:\Users\ghait\miniconda3\envs\lFB\lib\site-packages\transformers\trainer.py", line 2382, in evaluation_loop
    loss, logits, labels = self.prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\trainer\base.py", line 30, in prediction_step
    (loss, outputs) = self.compute_loss(
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\trainer\base.py", line 65, in compute_loss
    (losses, outputs) = model.compute_loss(
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\model.py", line 132, in compute_loss
    (outputs, batch) = self.forward(
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\model.py", line 191, in forward
    batch = self.prep_batch(batch=batch)
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\model.py", line 157, in prep_batch
    return self.embedder.prep_batch(batch=dict(batch))
    return self.mask_inputs(batch=batch_out)
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\embedder\csm.py", line 82, in mask_inputs
    [
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\embedder\csm.py", line 83, in <listcomp>
    torch.randint(
RuntimeError: random_ expects 'from' to be less than 'to', but got from=1 >= to=1
I think I might have gotten the model trained nonetheless. I will see tomorrow.
15/12/22
The models have trained. The evaluation phase of the downstream training seems to always fail 4 or 5 steps in
Traceback (most recent call last):
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\train.py", line 1087, in <module>
    trainer = train()
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\train.py", line 294, in train
    test_prediction = trainer.predict(test_dataset)
  File "C:\Users\ghait\miniconda3\envs\lFB\lib\site-packages\transformers\trainer.py", line 2282, in predict
    output = eval_loop(
  File "C:\Users\ghait\miniconda3\envs\lFB\lib\site-packages\transformers\trainer.py", line 2382, in evaluation_loop
    loss, logits, labels = self.prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\trainer\base.py", line 30, in prediction_step
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\embedder\csm.py", line 61, in prep_batch
    return self.mask_inputs(batch=batch_out)
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\embedder\csm.py", line 85, in mask_inputs
    [
  File "C:\Users\ghait\Repos\learningFromBrains\learning-from-brains\scripts\..\src\embedder\csm.py", line 86, in <listcomp>
    torch.randint(
RuntimeError: random_ expects 'from' to be less than 'to', but got from=1 >= to=1
  0%|▋                                                                                                                                              | 5/1000 [01:06<3:42:07, 13.39s/it] 
I recall seeing something similar to this issue when the input dimension was not appropriate to the task when I was adjusting the model for another data input in upstream training
'''python
input_shape = batch[inputs_key].size()
        print('input_shape')
        print(input_shape)
        print('batch[attention_mask][i]==1')
        print(batch['attention_mask'][0]==1)
        print(batch['attention_mask'].size())
        device = batch[inputs_key].device
        #print('mskinput')
        masking_i = torch.cat(
            [
                torch.randint(
                    low=1, # at least one seq value before mask!
                    high=sum(batch['attention_mask'][i]==1), # high is exclusive, so this accounts for 0-indexing
                    size=(1,),
                    device=device
                )
                for i in range(input_shape[0])
            ],
            dim=0
        )
'''
Here is the corresponding output of those print statements. As you can see, there are multiple True(s) here, hence, we expect var-high to be greater than 1.
'''
input_shape
torch.Size([64, 50, 1447])
batch[attention_mask][i]==1
tensor([ True,  True,  True,  True,  True,  True,  True,  True,  True,  True,
         True,  True, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False, False],
       device='cuda:0')
torch.Size([64, 50])

'''
The validation files are split randomly from the other files
'''python
def split_tarfile_paths_train_val(
    tarfile_paths,
    frac_val_per_dataset: float=0.05,
    n_val_subjects_per_dataset: int=None,
    n_test_subjects_per_dataset: int=None,
    n_train_subjects_per_dataset: int=None,
    min_val_per_dataset: int=2,
    seed: int=1234
    ) -> Tuple[str]:
    np.random.seed(seed)
    datasets = np.unique(
        [
            f.split('/')[-1].split('ds-')[1].split('_')[0]
            for f in tarfile_paths
        ]
    )
    train_tarfiles, val_tarfiles = [], []
    test_tarfiles = [] if n_test_subjects_per_dataset is not None else None
    
    for dataset in datasets:
        dataset_tarfiles = np.unique(
            [
                f for f in tarfile_paths
                if f'ds-{dataset}' in f
            ]
        )

        if n_val_subjects_per_dataset is None and \
           n_test_subjects_per_dataset is None and \
           n_train_subjects_per_dataset is None:
            np.random.shuffle(dataset_tarfiles)
            n_val = max(
                int(len(dataset_tarfiles)*frac_val_per_dataset),
                min_val_per_dataset
            )
            train_tarfiles += list(dataset_tarfiles[:-n_val])
            val_tarfiles += list(dataset_tarfiles[-n_val:])

        else:
            subjects = np.unique(
                [
                    f.split('_sub-')[1].split('_')[0]
                    for f in dataset_tarfiles
                ]
            )
            n_test_subjects_per_dataset = 0 if n_test_subjects_per_dataset is None else n_test_subjects_per_dataset
            assert n_val_subjects_per_dataset is not None,\
                'n_train_subjects_per_dataset and n_val_subjects_per_dataset must be specified'
            assert n_val_subjects_per_dataset < len(subjects),\
                'n_val_subjects_per_dataset must be smaller than the number of subjects'
            n_train_subjects_per_dataset = len(subjects)-n_val_subjects_per_dataset if n_train_subjects_per_dataset is None else n_train_subjects_per_dataset
            assert (
                n_val_subjects_per_dataset+\
                n_test_subjects_per_dataset+\
                n_train_subjects_per_dataset
            ) <= len(subjects), \
                f'Not enough subjects in dataset {dataset} for '\
                f'{n_val_subjects_per_dataset} val, '\
                f'{n_test_subjects_per_dataset} test, '\
                f'{n_train_subjects_per_dataset} train'

            validation_subjects = np.random.choice(
                subjects,
                n_val_subjects_per_dataset,
                replace=False
            )
            if n_test_subjects_per_dataset > 0:
                test_subjects = np.random.choice(
                    [s for s in subjects if s not in validation_subjects],
                    n_test_subjects_per_dataset,
                    replace=False
                )
            else:
                test_subjects = []

            train_subjects = [
                s for s in subjects
                if s not in validation_subjects
                and s not in test_subjects
            ][:n_train_subjects_per_dataset]

            for subject in subjects:
                
                if subject in validation_subjects:
                    val_tarfiles += [
                        f for f in dataset_tarfiles
                        if f'sub-{subject}' in f
                    ]
                
                elif subject in train_subjects:
                    train_tarfiles += [
                        f for f in dataset_tarfiles
                        if f'sub-{subject}' in f
                    ]
                
                elif subject in test_subjects:
                    test_tarfiles += [
                        f for f in dataset_tarfiles
                        if f'sub-{subject}' in f
                    ]

                else:
                    continue
    
    if test_tarfiles is None:
        return {
            'train': train_tarfiles,
            'validation': val_tarfiles,
        }
    
    else:
        return {
            'train': train_tarfiles,
            'validation': val_tarfiles,
            'test': test_tarfiles
        }
'''
Hence, I rule out the possibility of it being one sample that is of a different size. Perhaps the validation training runs on different settings than what is specified by the training command or what I hijacked with my config file. I think I will create another "pipeline analysis" for this wiki of the validation work tomorrow to see how it is different.

19/12/22
Super duper plan for installing my environment packages
1. try again installing mne with mamba first, then everything else since the mamba comand for mne has "override channels"
2. try screen installing mne through pip, then conda (which I find to be slower in general)
3. try installing into space_lin2 if I can modify the bashrc to accept that
4. copy the enviroment  folder from Dr Lin and see if that works.
5. Hope no one is on christmas break and ask them for an hour meeting

So that stalled out because
1. I did not have a base enviroment, for some reason
2. I did not have memory in my home folder
so I deleted my old enviroments that did not work anymore anyway, but that did not free up enough memory to move the anaconda folder, or to create a new base enviroment. So I just deleted all of anaconda (which was 26GB) and I will try again with miniconda. Though as I remember, miniconda is only 3gb smaller so, lets hope something changes.
![image](https://user-images.githubusercontent.com/50681161/208530123-c9e19216-cd52-45e1-a000-33236327b312.png)

I tried running with LFBplswork and found that pytorch was not installed. So I installed it, but it was still not installed.
'''
ModuleNotFoundError: No module named 'torchviz'
(LFBplswork) [mmajjani@lin2 learning-from-brains]$ conda install pytorch torchvision torchaudio pytorch-cuda=11.6 -c pytorch -c nvidia
Collecting package metadata: /
done
Solving environment: |
The environment is inconsistent, please check the package plan carefully
The following packages are causing the inconsistency:

  - conda-forge/noarch::terminado==0.17.1=pyh41d4057_0
  - conda-forge/noarch::jupyter_server_terminals==0.4.2=pyhd8ed1ab_0
  - conda-forge/noarch::ipython==8.7.0=pyh41d4057_0
  - conda-forge/noarch::ipykernel==6.19.2=pyh210e3f2_0
  - conda-forge/noarch::jupyter_server==2.0.1=pyhd8ed1ab_0
  - conda-forge/noarch::ipywidgets==8.0.3=pyhd8ed1ab_0
  - conda-forge/noarch::jupyter_console==6.4.4=pyhd8ed1ab_0
  - conda-forge/noarch::notebook-shim==0.2.2=pyhd8ed1ab_0
  - conda-forge/noarch::qtconsole-base==5.4.0=pyha770c72_0
  - conda-forge/noarch::ipyevents==2.0.1=pyhd8ed1ab_0
  - conda-forge/noarch::nbclassic==0.4.8=pyhd8ed1ab_0
  - conda-forge/noarch::qtconsole==5.4.0=pyhd8ed1ab_0
  - conda-forge/noarch::notebook==6.5.2=pyha770c72_1
  - conda-forge/linux-64::jupyter==1.0.0=py39hf3d152e_8
  - conda-forge/noarch::ipycanvas==0.13.1=pyhd8ed1ab_0
  - conda-forge/noarch::ipyvtklink==0.2.2=pyhd8ed1ab_0
  - conda-forge/linux-64::mne==1.2.3=ha770c72_0
done

## Package Plan ##

  environment location: /home/mmajjani/.conda/envs/LFBplswork

  added / updated specs:
    - pytorch
    - pytorch-cuda=11.6
    - torchaudio
    - torchvision


The following packages will be downloaded:

    package                    |            build
    ---------------------------|-----------------
    cuda-11.6.1                |                0           1 KB  nvidia
    cuda-libraries-11.6.1      |                0           1 KB  nvidia
    cuda-libraries-dev-11.6.1  |                0           2 KB  nvidia
    cuda-runtime-11.6.1        |                0           1 KB  nvidia
    cuda-toolkit-11.6.1        |                0           1 KB  nvidia
    cuda-tools-11.6.1          |                0           1 KB  nvidia
    cuda-visual-tools-11.6.1   |                0           1 KB  nvidia
    libcublas-11.9.2.110       |       h5e84587_0       300.8 MB  nvidia
    libcublas-dev-11.9.2.110   |       h5c901ab_0       310.9 MB  nvidia
    libcufft-10.7.1.112        |       hf425ae0_0        93.6 MB  nvidia
    libcufft-dev-10.7.1.112    |       ha5ce4c0_0       197.2 MB  nvidia
    libcusolver-11.3.4.124     |       h33c3c4e_0        87.0 MB  nvidia
    libcusolver-dev-11.3.4.124 |       h203c794_0        57.6 MB  nvidia
    libcusparse-11.7.2.124     |       h7538f96_0       160.9 MB  nvidia
    libcusparse-dev-11.7.2.124 |       hbbe9722_0       328.9 MB  nvidia
    libnpp-11.6.3.124          |       hd2722f0_0       118.4 MB  nvidia
    libnpp-dev-11.6.3.124      |       h3c42840_0       115.6 MB  nvidia
    libnvjpeg-11.6.2.124       |       hd473ad6_0         2.3 MB  nvidia
    libnvjpeg-dev-11.6.2.124   |       hb5906b9_0         2.0 MB  nvidia
    pytorch-1.13.1             |py3.9_cuda11.6_cudnn8.3.2_0        1.27 GB  pytorch
    pytorch-cuda-11.6          |       h867d48c_1           3 KB  pytorch
    torchaudio-0.13.1          |       py39_cu116         6.5 MB  pytorch
    torchvision-0.14.1         |       py39_cu116         7.6 MB  pytorch
    ------------------------------------------------------------
                                           Total:        3.02 GB

The following NEW packages will be INSTALLED:

  torchvision        pytorch/linux-64::torchvision-0.14.1-py39_cu116

The following packages will be UPDATED:

  pytorch                1.13.0-py3.9_cuda11.6_cudnn8.3.2_0 --> 1.13.1-py3.9_cuda11.6_cudnn8.3.2_0
  pytorch-cuda                              11.6-h867d48c_0 --> 11.6-h867d48c_1
  torchaudio                              0.13.0-py39_cu116 --> 0.13.1-py39_cu116

The following packages will be DOWNGRADED:

  cuda                                             11.6.2-0 --> 11.6.1-0
  cuda-libraries                                   11.6.2-0 --> 11.6.1-0
  cuda-libraries-dev                               11.6.2-0 --> 11.6.1-0
  cuda-runtime                                     11.6.2-0 --> 11.6.1-0
  cuda-toolkit                                     11.6.2-0 --> 11.6.1-0
  cuda-tools                                       11.6.2-0 --> 11.6.1-0
  cuda-visual-tools                                11.6.2-0 --> 11.6.1-0
  libcublas                                     11.11.3.6-0 --> 11.9.2.110-h5e84587_0
  libcublas-dev                                 11.11.3.6-0 --> 11.9.2.110-h5c901ab_0
  libcufft                                      10.9.0.58-0 --> 10.7.1.112-hf425ae0_0
  libcufft-dev                                  10.9.0.58-0 --> 10.7.1.112-ha5ce4c0_0
  libcusolver                                   11.4.1.48-0 --> 11.3.4.124-h33c3c4e_0
  libcusolver-dev                               11.4.1.48-0 --> 11.3.4.124-h203c794_0
  libcusparse                                   11.7.5.86-0 --> 11.7.2.124-h7538f96_0
  libcusparse-dev                               11.7.5.86-0 --> 11.7.2.124-hbbe9722_0
  libnpp                                        11.8.0.86-0 --> 11.6.3.124-hd2722f0_0
  libnpp-dev                                    11.8.0.86-0 --> 11.6.3.124-h3c42840_0
  libnvjpeg                                     11.9.0.86-0 --> 11.6.2.124-hd473ad6_0
  libnvjpeg-dev                                 11.9.0.86-0 --> 11.6.2.124-hb5906b9_0


Proceed ([y]/n)?

Downloading and Extracting Packages
pytorch-cuda-11.6    | 3 KB      | ############################################################################# | 100%
torchaudio-0.13.1    | 6.5 MB    | ############################################################################# | 100%
libcusparse-dev-11.7 | 328.9 MB  | ############################################################################# | 100%
libcusolver-dev-11.3 | 57.6 MB   | ############################################################################# | 100%
libnvjpeg-11.6.2.124 | 2.3 MB    | ############################################################################# | 100%
libnvjpeg-dev-11.6.2 | 2.0 MB    | ############################################################################# | 100%
libnpp-dev-11.6.3.12 | 115.6 MB  | ############################################################################# | 100%
libcublas-11.9.2.110 | 300.8 MB  | ############################################################################# | 100%
libcusolver-11.3.4.1 | 87.0 MB   | ############################################################################# | 100%
cuda-libraries-11.6. | 1 KB      | ############################################################################# | 100%
cuda-tools-11.6.1    | 1 KB      | ############################################################################# | 100%
cuda-11.6.1          | 1 KB      | ############################################################################# | 100%
libcusparse-11.7.2.1 | 160.9 MB  | ############################################################################# | 100%
cuda-visual-tools-11 | 1 KB      | ############################################################################# | 100%
pytorch-1.13.1       | 1.27 GB   | ############################################################################# | 100%
cuda-libraries-dev-1 | 2 KB      | ############################################################################# | 100%
libnpp-11.6.3.124    | 118.4 MB  | ############################################################################# | 100%
cuda-toolkit-11.6.1  | 1 KB      | ############################################################################# | 100%
libcufft-dev-10.7.1. | 197.2 MB  | ############################################################################# | 100%
cuda-runtime-11.6.1  | 1 KB      | ############################################################################# | 100%
libcufft-10.7.1.112  | 93.6 MB   | ############################################################################# | 100%
torchvision-0.14.1   | 7.6 MB    | ############################################################################# | 100%
libcublas-dev-11.9.2 | 310.9 MB  | ############################################################################# | 100%
Preparing transaction: done
Verifying transaction: done
Executing transaction: done
(LFBplswork) [mmajjani@lin2 learning-from-brains]$
(LFBplswork) [mmajjani@lin2 learning-from-brains]$
(LFBplswork) [mmajjani@lin2 learning-from-brains]$
(LFBplswork) [mmajjani@lin2 learning-from-brains]$
(LFBplswork) [mmajjani@lin2 learning-from-brains]$ python upstreamRun.py
2022-12-19 17:51:48.812584: I tensorflow/stream_executor/platform/default/dso_loader.cc:49] Successfully opened dynamic library libcudart.so.10.1
Traceback (most recent call last):
  File "/space_lin2/mmajjani/learning-from-brains/scripts/train.py", line 53, in <module>
    from src.batcher import make_batcher
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/__init__.py", line 8, in <module>
    from src import tools
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/tools/__init__.py", line 4, in <module>
    from src.tools.visualize import plot_model_graph
  File "/space_lin2/mmajjani/learning-from-brains/scripts/../src/tools/visualize.py", line 3, in <module>
    from torchviz import make_dot
ModuleNotFoundError: No module named 'torchviz'
'''




Why is the validation pipeline not working?
Going through the code, the validation data follows the training data up until the point it is sent to the transformers library

'''python
    trainer = Trainer(
        args=trainer_args,
        model_init=model_init,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        optimizers=optimizers,
        is_deepspeed=is_deepspeed
    )
'''
Here all the inputs seem to disapere, but I think that through **kwargs they are passed to the super method transformer.Trainer (which is the library)
'''python
class Trainer(transformers.Trainer):
    def __init__(
        self,
        is_deepspeed: bool = False,
        **kwargs
        ) -> None:
        super().__init__(**kwargs)
        self.name = "Trainer"
        self.is_deepspeed = is_deepspeed
'''

20/12/22
Following this command
'''bash
 fslregister --s sub-02 --mov sub-02/ses-a1/anat/sub-02_ses-a1_T1w.nii.gz --reg ./register.dat --maxangle 70 --initxfm
'''
we get this error
'''bash
ERROR: cannot find /space_lin2/mmajjani/ds002105/sub-02/mri/brainmask
itxfm1/anat/sub-02_ses-a1_T1w.nii.gz --reg ./register.dat --maxangle 70 --in
'''
I did not find any mri/brainmask or anything similar to that.
To get here I followed these tutorials https://surfer.nmr.mgh.harvard.edu/fswiki/MultiModalTutorialV6.0/MultiModalRegistration
https://surfer.nmr.mgh.harvard.edu/fswiki/SetupConfiguration_Linux
I found that the .chrsc file did not update. I had to type the source and setenv stuff myself. I copied the setup folder from Dr. Lin which contained sri-env.csh . Thankfully, that did not seem to need modification. 
'''bash
Note: FreeSurfer environment is needed to access tkmedit from mne_analyze. 
'''
Hopefully this is not a problem.
I managed to multi task a few environments (I put them onto LFBplswork using pip install. I gave up on using conda for any actual installing). I will have to create a config /run script tomorrow that loads in the appropriate paths.

21/12/22
'''bash
Traceback (most recent call last):
  File "/space_lin2/mmajjani/learningFromBrains/learning-from-brains/scripts/train.py", line 1087, in <module>
    trainer = train()
  File "/space_lin2/mmajjani/learningFromBrains/learning-from-brains/scripts/train.py", line 246, in train
    trainer = make_trainer(
  File "/space_lin2/mmajjani/learningFromBrains/learning-from-brains/scripts/../src/trainer/make.py", line 168, in make_trainer
    trainer_args = TrainingArguments(
TypeError: __init__() got an unexpected keyword argument 'optim'
'''

'''python
def make_trainer(
        model_init,
        training_style,
        train_dataset,
        validation_dataset,
        do_train: bool = True,
        do_eval: bool = True,
        run_name: str = None,
        output_dir: str = None,
        wandb_mode: str = 'online',
        overwrite_output_dir: bool = True,
        optimizers: Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        optim: str = 'adamw_hf', *** This is the offending line ***
        learning_rate: float = 1e-4,
        weight_decay: float = 0.1,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_epsilon: float = 1e-8,
        max_grad_norm: float = 1.0,
        per_device_train_batch_size: int = 64,
        per_device_eval_batch_size: int = 64,
        dataloader_num_workers: int = 0,
        max_steps: int = 400000,
        num_train_epochs: int = 1,
        lr_scheduler_type: str = 'linear',
        warmup_ratio: float = 0.01,
        evaluation_strategy: str = 'steps',
        prediction_loss_only: bool = False,
        logging_strategy: str = 'steps',
        save_strategy: str = 'steps',
        save_steps: int = 10000,
        logging_steps: int = 10000,
        eval_steps: int = None,
        logging_first_step: bool = True,
        greater_is_better: bool = True,
        seed: int = 1,
        fp16: bool = True,
        deepspeed: str = None,
        compute_metrics=None,
        **kwargs
) -> Trainer:

    """
    Make a Trainer object for training a model.
    Returns an instance of transformers.Trainer.

    See the HuggingFace transformers documentation for more details
    on input arguments:
    https://huggingface.co/transformers/main_classes/trainer.html

    Custom arguments:
    ---
    model_init: callable
        A callable that does not require any arguments and 
        returns model that is to be trained (see scripts.train.model_init)
    training_style: str
        The training style (ie., framework) to use.
        One of: 'BERT', 'CSM', 'NetBERT', 'autoencoder',
        'decoding'.
    train_dataset: src.batcher.dataset
        The training dataset, as generated by src.batcher.dataset
    validation_dataset: src.batcher.dataset
        The validation dataset, as generated by src.batcher.dataset

    Returns
    ----
    trainer: transformers.Trainer
    """

    trainer_args = TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        do_train=do_train,
        do_eval=do_eval,
        report_to='wandb' if wandb_mode in {'online', 'offline'} else "none",
        overwrite_output_dir=overwrite_output_dir,
        prediction_loss_only=prediction_loss_only,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        dataloader_num_workers=dataloader_num_workers,
        optim=optim,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        adam_beta1=adam_beta1,
        adam_beta2=adam_beta2,
        adam_epsilon=adam_epsilon,
        lr_scheduler_type=lr_scheduler_type,
        save_strategy=save_strategy,
        greater_is_better=greater_is_better,
        save_steps=save_steps,
        logging_strategy=logging_strategy,
        logging_first_step=logging_first_step,
        logging_steps=logging_steps,
        evaluation_strategy=evaluation_strategy,
        eval_steps=eval_steps if eval_steps is not None else logging_steps,
        seed=seed,
        # ValueError: Mixed precision training with AMP or APEX (`--fp16` or `--bf16`) and half precision evaluation (`--fp16_full_eval` or `--bf16_full_eval`) can only be used on CUDA devices.
        # TODO
        # fp16=fp16,
        max_grad_norm=max_grad_norm,
        deepspeed=deepspeed,
        **kwargs
    )

    data_collator = _cat_data_collator
    is_deepspeed = deepspeed is not None
    # TODO: custom compute_metrics so far not working in multi-gpu setting
    compute_metrics = decoding_accuracy_metrics if training_style == 'decoding' and compute_metrics is None else compute_metrics

    trainer = Trainer(
        args=trainer_args,
        model_init=model_init,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        optimizers=optimizers,
        is_deepspeed=is_deepspeed
    )

    trainer.add_callback(CSVLogCallback)

    return trainer
'''
This is today's error. I adjusted some paths to work relative to the base directory. After that I was met with this error. 
I shifted to updating things with git pull/fetch rather then copying files over. When I later tried to replace the files by hand, I noticed that the files on my computer were consistently larger. For clarity, there is no error when I run the code on my computer. Looking at the code, I do not really get the point of the first block considering that the train.py has these same hard coded arguments trying to be passed through.


27/12/22
Today I wanted to check on the training I had set last week.
![image](https://user-images.githubusercontent.com/50681161/209683635-ccc3b737-d56a-4172-8d39-642a80a3f887.png)
The result can be captured by this "screen" image which is unfortunately not scrollable.
Perhaps I can simply accommodate this clean, detrend thing as I did with other variations, or maybe I need a more robust system that takes in all file paths and uses paths that contain some phrases such as 100307 and REST rather than match an exact path.

28/12/22
Today we set the SSRL to train on all the hcp data, left side and right side. I put in some variable masking as I was torn between having a conservative or larger mask. It can be noted that this configuration takes four hours an epoch.

29/12/22
Today we started training the upstream model using the new encoder

30/12/22
The model crashed a few thousand samples in when a filename had phrases such as "detrend." I revised the data loader with Glob so as to avoid similar issues.

2/1/23
{'masking_loss': tensor(0.5333, device='cuda:0'), 'loss': tensor(0.5333, device='cuda:0')}
100%|█████████████████████████████████████████████████████████████████████████████| 1000/1000 [1:37:15<00:00,  5.84s/it]
This is the result of training the upstream model on all the data. The data loader seemed to work. I will continue updating the model to accept both halves. From there, I may train an encoder on the unprocessed fmri data just in case we are not able to convert the downstream dataset to stc files. It may be a better decision to just swap the downstream dataset, but then I would have to convert it to the difumo tar files. 
Today I also wrote a filtering process into the earliest point of the dataloader for the algorithm as some files were still going unpaired and the model called me out with an assertion error when I tried to remove samples from the batch.

3/1/23
we start today with this error from yesterday 
    fmriData=fmriData[:,int(sample)]
TypeError: memoryview: invalid slice key
Even though all we are changing is the : dimension size. After sleeping on it, I suspect that through np.concat this is now a numpy array as opposed to whatever it used to be is no longer happy with this arrangement.

3/1/23
I ran the upstream paradigm on one training step (that would be a btach of 256 samples). I will now leave the model to run on a thousand and see if I can figure something out for the downstream training in the mean time. 
{'eval_loss': 0.6885608434677124, 'eval_runtime': 143.5294, 'eval_samples_per_second': 1.784, 'eval_steps_per_second': 0.007, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [06:26<00:00, 242.89s/itSaving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-04_14-10-14/checkpoint-1
Trainer.model is not a `PreTrainedModel`, only saving its state dict.


Training completed. Do not forget to share your model on huggingface.co/models =)


{'train_runtime': 386.8805, 'train_samples_per_second': 0.662, 'train_steps_per_second': 0.003, 'train_loss': 0.6804746389389038, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [06:26<00:00, 386.88s/it]
Saving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-04_14-10-14/model_final
Trainer.model is not a `PreTrainedModel`, only saving its state dict.
(LFBplswork) [mmajjani@lin2 learning-from-brains]$

7/1/23
This is the output of the double sided stc upstream training
'''
{'masking_loss': tensor(0.4052, device='cuda:0'), 'loss': tensor(0.4052, device='cuda:0')}
                                                                                                                        {'eval_loss': 0.40206581354141235, 'eval_runtime': 9469.5604, 'eval_samples_per_second': 2.703, 'eval_steps_per_second': 0.011, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████████████| 1000/1000 [55:43:51<00:00, 83.74s/it]                                                                                                             Saving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-04_14-24-23/checkpoint-1000
Trainer.model is not a `PreTrainedModel`, only saving its state dict.


Training completed. Do not forget to share your model on huggingface.co/models =)


                                                                                                                        {'train_runtime': 200632.2647, 'train_samples_per_second': 1.276, 'train_steps_per_second': 0.005, 'train_loss': 0.42835482966899874, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████████████| 1000/1000 [55:43:52<00:00,100%|██████████████████████████████████████████████████████████████████████████████████████| 1000/1000 [55:43:52<00:00, 200.63s/it]
Saving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-04_14-24-23/model_final
'''

The 3D encoder I trained worked, but crashed on a saveimage which I had left in
'''
Epoch 0 Timepoint 404: 100%|█| 3995/3995 [31:08:51<00:00, 28.07s/it, data=train, epoch_loss=tensor(1.8557e-05, device='c
Traceback (most recent call last):
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/PIL/Image.py", line 2813, in fromarray
    mode, rawmode = _fromarray_typemap[typekey]
KeyError: ((1, 1, 88), '|u1')

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/space_lin2/mmajjani/learningFromBrains/learning-from-brains/cnnFeature/ssrl3D.py", line 141, in <module>
    save_image(saveImg, configs.resultPath + '/image_train_{}_{}.png'.format(epoch,epoch_loss))
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/torch/autograd/grad_mode.py", line 27, in decorate_context
    return func(*args, **kwargs)
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/torchvision/utils.py", line 150, in save_image
    im = Image.fromarray(ndarr)
  File "/home/mmajjani/.conda/envs/LFBplswork/lib/python3.9/site-packages/PIL/Image.py", line 2815, in fromarray
    raise TypeError("Cannot handle this data type: %s, %s" % typekey) from e
TypeError: Cannot handle this data type: (1, 1, 88), |u1
(LFBplswork) [mmajjani@lin2 learning-from-brains]$
'''
So lets take that out and let the model try again
Also, I ran a fresh original copy of the model to get these results (with the same number of steps and batch size)
'''
***** Running Evaluation *****
  Num examples = 25600
  Batch size = 256
{'eval_loss': 0.7148866057395935, 'eval_runtime': 130.8604, 'eval_samples_per_second': 195.628, 'eval_steps_per_second': 0.764, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████| 1000/1000 [37:32<00:00,  1.31s/it]Saving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-07_17-12-35/checkpoint-1000
Trainer.model is not a `PreTrainedModel`, only saving its state dict.


Training completed. Do not forget to share your model on huggingface.co/models =)


{'train_runtime': 2253.015, 'train_samples_per_second': 113.626, 'train_steps_per_second': 0.444, 'train_loss': 0.7271906876564026, 'epoch': 1.0}
100%|███████████████████████████████████████████████████████████████████████████████| 1000/1000 [37:33<00:00,  2.25s/it]
Saving model checkpoint to results/models/upstream/HCP/GPT_lrs-4_hds-12_embd-768_train-CSM_lr-0001_bs-256_drp-01_2023-01-07_17-12-35/model_final
Trainer.model is not a `PreTrainedModel`, only saving its state dict.
'''
After reading an article on how to loss and accuracy, I found that there is apparently, no mathematical correlation between the two metrics. Perhaps my own reconstruction metric would be most agreeable. I think I would have to find an example else I would probably end up just rewriting a common loss function.