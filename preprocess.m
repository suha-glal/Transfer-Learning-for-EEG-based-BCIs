function [data,model] = preprocess(bciexp)
% this function is part of the example code provided with the dataset
% Reichert et al., 2020, Impact of stimulus features on the performance of a 
% gaze-independent brain-computer interface based on covert spatial attention shifts. 
% Frontiers in Neuroscience. (accepted) doi: 10.3389/fnins.2020.591777

%% section 2.4, Reichert et al, 2020
% define parameters
downsampfac = 5; % downsampling factor, 250Hz/5 = 50Hz
passband = [1, 12.5]; % cutoff frequencies for bandpass filter
interval_length = 0.75; % length of analysis interval in seconds

% here we include only parieto-occipital channels
chanOfInterest = {'O9';'CP1';'CP2';'O10';'P7';'P3';'Pz';'P4';...
                  'P8';'PO7';'PO3';'Oz';'PO4';'PO8'}; % channels to include

% determine channel mapping
chans = zeros(size(chanOfInterest));
for k=1:length(chans)
    chans(k)=find( strcmp(chanOfInterest{k},bciexp.label));
end

% we use left mastoid below for rereferencing
lmastchan = strcmp('LMAST',bciexp.label); 

% bandpass filter coefficients
[butterB, butterA ] = butter( 2, passband / ( bciexp.srate / 2)); 

% determine number of samples per analysis window
nWinSamp = floor( interval_length * bciexp.srate/downsampfac)-1;

% define interval relative to stimulus onset
interval = 0:nWinSamp-1;

% number of stimuli per trial
nStim = sum( diff( sum( bciexp.stim( :, :, 1))) > 0);

% number of available trials
nTrials = size( bciexp.data,3); 

% number of channels
nChan = length( chans); 

% Initialize the matrices for  segmented data and model functions
data = zeros(nChan,nWinSamp,nStim,nTrials);
model = zeros(nWinSamp,nWinSamp,nStim,nTrials);

% loop over all trials
for tr=1:nTrials
    
    % right mastoid was reference; we rereference the data to (RMAST+LMAST)/2
    rdat = bsxfun( @minus, bciexp.data( chans, :, tr), bciexp.data( lmastchan, :, tr)/2);
    
    % filter and resample the data
    rdat = resample( filtfilt( butterB, butterA, rdat'), 1, downsampfac);
    
    % aggregate stimulus information such that
    % 1 corresponds to green ('yes') was left, -1 to opposite     
    stim = double( diff( [0, bciexp.stim( 1, :, tr)]) > 0) + ...
                    - double( diff( [ 0, bciexp.stim( 2, :, tr)]) > 0);
    
    % determine stimulus onsets
    stimOnsets = find( stim~=0 );
    
    % loop over all stimuli in a trial
    for st = 1: nStim        
        % determine interval
        idx = ceil( stimOnsets( st) / downsampfac) + interval;
        
        % cut out the resampled data
        data(:,:,st,tr) = rdat(idx,:)';
        
        % we map left green cross presentations to positive Identity matrix
        % and left red cross presentations to negative Identity matrix
        model(:,:,st,tr) = stim( stimOnsets( st)) .* eye(nWinSamp);
    end    
end