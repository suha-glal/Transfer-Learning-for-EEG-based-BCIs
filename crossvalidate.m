function perf = crossvalidate(data,model,label)
% this function is part of the example code provided with the dataset
% Reichert et al., 2020, Impact of stimulus features on the performance of a 
% gaze-independent brain-computer interface based on covert spatial attention shifts. 
% Frontiers in Neuroscience.doi:  (accepted) doi: 10.3389/fnins.2020.591777

nFolds = length( label) / 24; % performs leave one run out, given 24 trials per run
foldIdx = ceil( ( 1 : size( data, 4)) / ( size( data, 4)/ nFolds));
foldIDs = unique( foldIdx);

perf.label = label;
perf.prediction = cell( size( label));

% start cross validation
for fk = 1:length( foldIDs)
    
    % determine test indices
    testIdx = foldIdx == foldIDs(fk);
    
    % determine training indices
    trainIdx = foldIdx ~= foldIDs(fk);
    
    % apply CCA-based spatial filter approach
    T = filterspatially( data( :, :, :, trainIdx), model( :, :, :, trainIdx), label( trainIdx));
    
    % apply estimated correlation coefficients to decode the sequence
    perf.prediction( testIdx) = applyfilter( T, data( :, :, :, testIdx), model( :, :, :, testIdx));    
end

% calculate accuracy
perf.accuracy = sum( strcmp(perf.prediction, perf.label)) / length(perf.label);