The repo - https://github.com/UnResolvedExpression/learningFromBrains

Research question
Can we create a dictionary of the brain's connectome at each time point that includes information not included by the DIFUMO system (https://www.sciencedirect.com/science/article/pii/S1053811920306121)?

Proposed solutions
We will train an encoder in a self supervised representation learning style (SSRL). We will then pass n (n>1024 hopefully) samples through this encoder with no masking and choose the 1024 encoded samples that best represent the set of n encoded samples. Perhaps PCA or such a technology can be experimented with instead of choosing 1024 samples.

Pipeline Summary
We leverage the learningfrombrains (https://arxiv.org/pdf/2206.11417.pdf) repo which uses DIFUMO in a Casual Sequence Modeling (CSM) training style on a gpt-2 transformer. The downstream performance of this transformer will hopefully increase, indicating that new information was brought in by our dictionary implementation. Whenever a sample is loaded into preprocessing, its meta information if used to call in a corresponding sample from the encoder.
The encoder is trained in a SSRL fashion with a context prediction task, masking the sample and then training off the MSE. The SSRL is taken from a personal project (https://github.com/UnResolvedExpression/SelfSupervisedFeatureLearning).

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




