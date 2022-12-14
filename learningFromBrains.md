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





