The repo - https://github.com/UnResolvedExpression/learningFromBrains

Research question
Can we create a dictionary of the brain's connectome at each time point that includes information not included by the DIFUMO system (https://www.sciencedirect.com/science/article/pii/S1053811920306121)?

Proposed solutions
We will train an encoder in a self supervised representation learning style (SSRL). We will then pass n (n>1024 hopefully) samples through this encoder with no masking and choose the 1024 encoded samples that best represent the set of n encoded samples. Perhaps PCA or such a technology can be experimented with instead of choosing 1024 samples.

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

