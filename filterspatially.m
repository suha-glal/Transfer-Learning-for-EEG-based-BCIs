function T = filterspatially(data,model,label)
% this function is part of the example code provided with the dataset
% Reichert et al., 2020, Impact of stimulus features on the performance of a 
% gaze-independent brain-computer interface based on covert spatial attention shifts. 
% Frontiers in Neuroscience. (accepted) doi: 10.3389/fnins.2020.591777

%% Section 2.5.1, Reichert et al., 2020
T.classes = {'yes','no'};

% build the data matrices
nChan = size( data, 1);
nTrialSamp = size( data,2) * size( data, 3);
X = zeros( nTrialSamp * size( data, 4), size( data,1));
Y = zeros( nTrialSamp * size( model, 4), size( model,1));
idx = 0;
% concatenate trials
for tr = 1: size( data, 4)
    idx = idx( end) + ( 1: nTrialSamp);
    X( idx, :) = reshape( permute( data( :, :, :, tr), [ 2, 3, 1]), nTrialSamp, nChan);
    % We map the labels such that if class1 ('Yes') was the target, y_sign
    % is positive and negative otherwise and multiply it with the model
    % which is positive if Green (Yes) was Left and negative if Red (No)
    % was Left (and Yes was right). Consequently, Target left is positive
    % and target right is negative. Y'*X then subtracts right visual field 
    % presentations from left visual field presentations
    y_sign = strcmp( label{ tr}, T.classes{ 1}) * 2 - 1;
    Y( idx, :) = y_sign * reshape( permute( ...
                      model( :, :, :, tr), [ 2, 3, 1]), nTrialSamp, size( model, 1));
end

% determine optimal weightings that maximize correlation
[T.A, T.B, T.R, ~, ~, T.STATS] = canoncorr( X, Y);

significantChans = find(T.STATS.p < 0.05);
if length(significantChans) < 2
    % we use a minimum of two channels
    significantChans = 1:2;
end

% store the canonical coefficients 
T.A = T.A(:,significantChans);
T.B = T.B(:,significantChans);
T.R = T.R(:,significantChans);
