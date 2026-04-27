function [alignedSourceData, alignedTargetData] = applyCORAL(sourceData, targetData)
% applyCORAL - Applies Correlation Alignment to source data.

nChan = size(sourceData, 1);
nTrialsSource = size(sourceData, 4);

% Reshape source data
X_source = reshape(sourceData, nChan, []);
% Reshape target data
X_target = reshape(targetData, nChan, []);

% Compute covariance matrices
covSource = cov(X_source');
covTarget = cov(X_target');

% Compute whitening transformation for source data
[E_s, D_s] = eig(covSource);
W_s = E_s * diag(1 ./ sqrt(diag(D_s))) * E_s';

% Re-coloring transformation using target covariance
[E_t, D_t] = eig(covTarget);
C_t = E_t * diag(sqrt(diag(D_t))) * E_t';

% Alignment matrix
A_coral = C_t * W_s;

% Apply alignment to source data
X_source_aligned = A_coral * X_source;

% Reshape back to original dimensions
alignedSourceData = reshape(X_source_aligned, size(sourceData));

% Target data remains the same
alignedTargetData = targetData;
end
