function [alignedSourceData, alignedTargetData] = applyRPA(sourceData, targetData)
% applyRPA - Applies Riemannian Procrustes Analysis to align source and target data.
%
% Syntax:  [alignedSourceData, alignedTargetData] = applyRPA(sourceData, targetData)
%
% Inputs:
%    sourceData - EEG data from source subjects (channels x samples x stimuli x trials)
%    targetData - EEG data from target subject (channels x samples x stimuli x trials)
%
% Outputs:
%    alignedSourceData - RPA-aligned EEG data from source subjects
%    alignedTargetData - EEG data from target subject (unaltered)

% Compute covariance matrices for source and target data
nChan = size(sourceData, 1);
nTrialsSource = size(sourceData, 4);
nTrialsTarget = size(targetData, 4);

covSource = zeros(nChan, nChan, nTrialsSource);
covTarget = zeros(nChan, nChan, nTrialsTarget);

for tr = 1:nTrialsSource
    X = reshape(sourceData(:, :, :, tr), nChan, []);
    covSource(:, :, tr) = cov(X');
end

for tr = 1:nTrialsTarget
    X = reshape(targetData(:, :, :, tr), nChan, []);
    covTarget(:, :, tr) = cov(X');
end

% Compute mean covariance matrices
meanCovSource = mean(covSource, 3);
meanCovTarget = mean(covTarget, 3);

% Compute whitening matrix for source data
[E_s, D_s] = eig(meanCovSource);
W_s = E_s * diag(1 ./ sqrt(diag(D_s))) * E_s';

% Compute whitening matrix for target data
[E_t, D_t] = eig(meanCovTarget);
W_t = E_t * diag(1 ./ sqrt(diag(D_t))) * E_t';

% Compute alignment matrix
T_rpa = W_t * pinv(W_s);

% Apply alignment to source data
alignedSourceData = zeros(size(sourceData));
for tr = 1:nTrialsSource
    X = reshape(sourceData(:, :, :, tr), nChan, []);
    X_aligned = T_rpa * X;
    alignedSourceData(:, :, :, tr) = reshape(X_aligned, size(sourceData, 1), size(sourceData, 2), size(sourceData, 3));
end

% Target data remains the same
alignedTargetData = targetData;
end
