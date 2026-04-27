% This is a sample script that performs a leave-one-run out
% cross-validation on the BCI data without considering differences in
% stimulation parameters eccentricity and symbol size. The decoding
% algorithm used is based on the algorithm used in 
% Reichert et al., 2020, Impact of stimulus features on the performance of a 
% gaze-independent brain-computer interface based on covert spatial attention shifts. 
% Frontiers in Neuroscience. (accepted) doi: 10.3389/fnins.2020.591777

datapath = './data/';

% get list of files for all subjects
flist = dir([ datapath, 'P*.mat']);  

if isempty(flist)
    disp('Data not found. Please define the correct data path.');
end

for sk = 1:length(flist)
    fprintf('Analyzing %s , ',flist(sk).name);
    % load data structures
    load( [ datapath, flist(sk).name]);
    % preprocess data: segment, filter and downsample data; define model
    [ data, model] = preprocess( bciexp);
    % perform leave-one run out cross-validation  
    perf = crossvalidate( data, model, bciexp.intention);
    fprintf('accuracy = %3.2f%% \n', perf.accuracy * 100);
end