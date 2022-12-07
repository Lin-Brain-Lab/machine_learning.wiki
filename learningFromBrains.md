The repo - https://github.com/UnResolvedExpression/learningFromBrains

Research question

Proposed solutions

Pipeline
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



