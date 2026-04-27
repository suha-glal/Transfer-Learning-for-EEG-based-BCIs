function prediction = applyfilter( T, data, model)
% this function is part of the example code provided with the dataset
% Reichert et al., 2020, Impact of stimulus features on the performance of a 
% gaze-independent brain-computer interface based on covert spatial attention shifts. 
% Frontiers in Neuroscience. (accepted) doi: 10.3389/fnins.2020.591777


%% Section 2.5.2, Reichert et al. 2020
prediction = cell( size( data, 4), 1);

for tr = 1: size( data, 4)
    
    % concatenate the stimuli of a trial
    X = reshape( permute( data( :, :, :, tr), [ 2, 3, 1]), ...
        size( data, 2) * size( data, 3), size( data, 1));

    % apply spatial filter
    X = X * T.A;
    
    % reshape the model matrix representing canonical difference waves 
    Y = reshape( permute( model( :, :, :, tr), [ 2, 3, 1]), ...
        size( model, 2) * size( model, 3), size( model, 1)) * T.B;
    
    % calculate correlations
    R = diag( corr( X, Y));
    
    % find the highest absolute correlation
    [hR, hP]=max( abs( R));
    
    % map result to class (if R is positive, class1 (Yes) else class2 (No)
    prediction( tr) = T.classes( 2 - double( R( hP) > 0));
end